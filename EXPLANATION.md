# Japanese Stable CLIP 画像分類プログラム解説

## 目次
1. [概要](#概要)
2. [プログラムの全体構造](#プログラムの全体構造)
3. [主要な関数の詳細](#主要な関数の詳細)
4. [分類の仕組み](#分類の仕組み)
5. [実行例](#実行例)

## 概要

このプログラムは、Stability AI が提供する Japanese Stable CLIP モデルを使用して、画像を日本語のラベルで分類します。

**CLIPとは？**
- Contrastive Language-Image Pre-training の略
- 画像とテキストを同じ埋め込み空間にマッピングする技術
- ゼロショット分類が可能（事前に学習していないラベルでも分類できる）

**使用モデル**
- `stabilityai/japanese-stable-clip-vit-l-16`
- Vision Transformer (ViT-L/16) アーキテクチャ
- 日本語テキストに対応

## プログラムの全体構造

```
sample_classification.py
├── load_image()           # 画像の読み込み
├── _basic_clean()         # テキストのクリーニング
├── _whitespace_clean()    # 空白文字の正規化
├── _tokenize_labels()     # 日本語ラベルのトークン化
├── load_pipeline()        # モデルとプロセッサの読み込み
├── rank_labels()          # 画像分類のメイン処理
└── main()                 # エントリーポイント
```

## 主要な関数の詳細

### 1. `load_image(image_path: Path) -> Image.Image`

**役割**: 画像ファイルを読み込んでRGB形式に変換

```python
def load_image(image_path: Path) -> Image.Image:
    image = Image.open(image_path)
    return image.convert("RGB")
```

- PIL (Pillow) を使用して画像を開く
- RGB形式に変換（モデルが期待する形式）
- RGBA、グレースケールなど異なる形式も統一

---

### 2. `_tokenize_labels(tokenizer, labels) -> dict[str, torch.Tensor]`

**役割**: 日本語ラベルをモデルが理解できるトークンIDに変換

**処理フロー**:

```python
def _tokenize_labels(tokenizer: AutoTokenizer, labels: Iterable[str]) -> dict[str, torch.Tensor]:
    # ステップ1: テキストのクリーニング
    cleaned = [_whitespace_clean(_basic_clean(label)) for label in labels]

    # ステップ2: 最大長の設定
    max_len = getattr(tokenizer, "model_max_length", 77)
    max_len = max(2, max_len)

    # ステップ3: トークン化（BOSトークンは除く）
    encoded = tokenizer(
        cleaned,
        max_length=max_len - 1,
        padding="max_length",
        truncation=True,
        add_special_tokens=False,
    )

    # ステップ4: BOSトークンIDの取得
    bos = tokenizer.bos_token_id
    if bos is None:
        raise RuntimeError("トークナイザーに BOS トークンが設定されていません。")

    # ステップ5: BOSトークンを各ラベルの先頭に追加
    input_ids = []
    attention_masks = []
    position_ids = []

    for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"]):
        input_ids.append([bos] + ids)
        attention_masks.append([1] + mask)
        position_ids.append(list(range(len(input_ids[-1]))))

    # ステップ6: PyTorchテンソルに変換
    input_tensor = torch.tensor(input_ids, dtype=torch.long)
    mask_tensor = torch.tensor(attention_masks, dtype=torch.long)
    position_tensor = torch.tensor(position_ids, dtype=torch.long)

    return {
        "input_ids": input_tensor,
        "attention_mask": mask_tensor,
        "position_ids": position_tensor,
    }
```

**各パラメータの意味**:

- **input_ids**: トークンIDのシーケンス（例: `[101, 2345, 6789, ...]`）
- **attention_mask**: どのトークンに注意を払うか（`1`=有効、`0`=パディング）
- **position_ids**: 各トークンの位置情報（例: `[0, 1, 2, 3, ...]`）

**例**:
```python
# 入力: ["猫", "犬"]
# 出力:
{
    "input_ids": [[101, 45234, 0, 0, ...], [101, 67890, 0, 0, ...]],
    "attention_mask": [[1, 1, 0, 0, ...], [1, 1, 0, 0, ...]],
    "position_ids": [[0, 1, 2, 3, ...], [0, 1, 2, 3, ...]]
}
```

---

### 3. `load_pipeline() -> Tuple[AutoImageProcessor, AutoTokenizer, AutoModel, torch.device]`

**役割**: HuggingFace Hub からモデルとプロセッサをダウンロード・初期化

```python
def load_pipeline() -> Tuple[AutoImageProcessor, AutoTokenizer, AutoModel, torch.device]:
    _ensure_safe_config_repr()

    # 認証トークンの取得
    auth_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or HfFolder.get_token()
    auth_kwargs = {}
    if auth_token:
        auth_kwargs["token"] = auth_token

    try:
        # 画像プロセッサの読み込み
        processor = AutoImageProcessor.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            **auth_kwargs,
        )

        # トークナイザの読み込み
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            **auth_kwargs,
        )

        # モデルの読み込み
        model = AutoModel.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            **auth_kwargs,
        )
    except GatedRepoError as exc:
        raise RuntimeError(
            "指定されたモデルはアクセス制限付きです。Hugging Face での承認とトークン設定を確認してください。"
        ) from exc

    # デバイスの選択（GPU or CPU）
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    return processor, tokenizer, model, device
```

**ポイント**:
- ゲート付きリポジトリにアクセスするため、HuggingFace トークンが必要
- `trust_remote_code=True` により、カスタムモデルコードの実行を許可
- GPU が利用可能な場合は自動的に使用

---

### 4. `rank_labels() -> list[tuple[str, float]]` ⭐ 最重要

**役割**: 画像分類のメイン処理。画像とラベルの類似度を計算してランキング

```python
def rank_labels(
    image_path: Path,
    labels: Iterable[str],
    processor: AutoImageProcessor,
    tokenizer: AutoTokenizer,
    model: AutoModel,
    device: torch.device,
) -> list[tuple[str, float]]:
    label_list = list(labels)
    image = load_image(image_path)

    # ステップ1: 画像の前処理
    image_inputs = processor(images=image, return_tensors="pt")

    # ステップ2: テキストのトークン化
    text_inputs = _tokenize_labels(tokenizer, label_list)

    # ステップ3: テンソルをデバイスに転送（GPU or CPU）
    image_tensors = {k: v.to(device) if torch.is_tensor(v) else v for k, v in image_inputs.items()}
    text_tensors = {k: v.to(device) if torch.is_tensor(v) else v for k, v in text_inputs.items()}

    # ステップ4: モデルで特徴量抽出
    with torch.no_grad():  # 勾配計算を無効化（推論のみ）
        # 画像の特徴量ベクトル（例: 768次元）
        image_features = model.get_image_features(**image_tensors)

        # テキストの特徴量ベクトル（例: 768次元）
        text_features = model.get_text_features(**text_tensors)

        # ステップ5: 類似度の計算（内積）
        logits = (100.0 * image_features @ text_features.T)

        # ステップ6: ソフトマックスで確率に変換
        probs = logits.softmax(dim=-1).squeeze(0).cpu()

    # ステップ7: 確率の高い順にソート
    return sorted(zip(label_list, probs.tolist()), key=lambda item: item[1], reverse=True)
```

**詳細解説**:

#### ステップ5: 類似度の計算

```python
logits = (100.0 * image_features @ text_features.T)
```

- `@` は行列の内積演算子
- `image_features`: `[1, 768]` の形状（1枚の画像の特徴量）
- `text_features`: `[N, 768]` の形状（Nはラベル数）
- `text_features.T`: 転置して `[768, N]` に
- 結果: `[1, N]` の形状（各ラベルとの類似度スコア）
- `100.0` を掛けるのは、スコアのスケーリング

**例**:
```python
# 4つのラベル ["猫", "犬", "鳥", "魚"] の場合
image_features @ text_features.T
# → [[0.85, 0.12, 0.05, 0.03]]  # 生のスコア
# → [[85.0, 12.0, 5.0, 3.0]]     # 100倍した値
```

#### ステップ6: ソフトマックスで確率化

```python
probs = logits.softmax(dim=-1).squeeze(0).cpu()
```

- `softmax`: すべてのスコアを確率（合計1.0）に変換
- `squeeze(0)`: `[1, N]` → `[N]` に次元削減
- `cpu()`: GPU メモリから CPU メモリに転送

**ソフトマックスの計算式**:
```
P(ラベルi) = exp(スコアi) / Σ exp(スコアj)
```

**例**:
```python
# logits: [85.0, 12.0, 5.0, 3.0]
# ↓ ソフトマックス
# probs: [0.9997, 0.0002, 0.0001, 0.0000]
```

#### ステップ7: ソート

```python
return sorted(zip(label_list, probs.tolist()), key=lambda item: item[1], reverse=True)
```

- `zip(label_list, probs.tolist())`: ラベルと確率をペアにする
  - 例: `[("猫", 0.9997), ("犬", 0.0002), ("鳥", 0.0001), ("魚", 0.0000)]`
- `key=lambda item: item[1]`: タプルの2番目の要素（確率）でソート
- `reverse=True`: 降順（高い順）

**結果**:
```python
[
    ("猫", 0.9997),   # 最も確率が高い
    ("犬", 0.0002),
    ("鳥", 0.0001),
    ("魚", 0.0000)
]
```

---

## 分類の仕組み

### CLIPの基本原理

```
┌─────────────┐                    ┌─────────────┐
│   画像      │                    │ テキスト    │
│ (猫の写真)  │                    │  "猫"       │
└──────┬──────┘                    └──────┬──────┘
       │                                  │
       │ Vision Encoder                   │ Text Encoder
       │ (ViT-L/16)                       │ (Transformer)
       ▼                                  ▼
┌─────────────┐                    ┌─────────────┐
│ 画像特徴量  │                    │ テキスト    │
│ [768次元]   │                    │ 特徴量      │
│             │◄───── 内積 ──────►│ [768次元]   │
└─────────────┘                    └─────────────┘
       │                                  │
       └──────────────┬───────────────────┘
                      ▼
                類似度スコア
              (高いほど類似)
```

### ゼロショット分類の流れ

1. **事前学習**（Stability AIが実施済み）
   - 大量の画像とテキストのペアで学習
   - 画像とテキストを同じ埋め込み空間にマッピング

2. **推論時**（このプログラムが実行）
   - 新しい画像の特徴量を抽出
   - 任意のラベル（学習時に見ていなくてもOK）の特徴量を抽出
   - 内積で類似度を計算
   - 最も類似度の高いラベルを選択

### なぜ「ゼロショット」なのか？

従来の画像分類モデルは、特定のクラス（例: 猫、犬、鳥）で学習する必要がありました。しかしCLIPは：

- **学習時**: 「猫の画像」と「猫というテキスト」が近くなるように学習
- **推論時**: 「バスルームの画像」という未学習のカテゴリでも、「バスルーム」というテキストとの類似度を計算できる

つまり、**追加の学習なし（ゼロショット）で新しいカテゴリを分類**できます。

---

## 実行例

### 基本的な使い方

```bash
docker run --rm \
  -e HF_TOKEN=your_token_here \
  -v "$(pwd)/samples:/app/samples" \
  -v "$(pwd)/.cache/huggingface:/app/.cache/huggingface" \
  japanese-clip-sample \
  python sample_classification.py samples/cat.jpg \
  --labels 猫 犬 鳥 魚 \
  --top-k 4
```

### 出力例

```
Image: samples/cat.jpg
Top predictions:
  1.0000  猫
  0.0000  犬
  0.0000  鳥
  0.0000  魚
Predicted label: 猫
```

### 様々なラベルでの分類

#### 動物の分類
```bash
python sample_classification.py samples/cat.jpg \
  --labels 猫 犬 鳥 魚 ライオン ゾウ \
  --top-k 3
```

#### 室内空間の分類
```bash
python sample_classification.py samples/bathroom.jpg \
  --labels バスルーム キッチン リビング 寝室 オフィス \
  --top-k 3
```

#### 建物の分類
```bash
python sample_classification.py samples/house.jpg \
  --labels 家 オフィスビル 学校 病院 駅 \
  --top-k 3
```

### パラメータの説明

- `image`: 分類する画像のパス（必須）
- `--labels`: 候補となる日本語ラベル（必須、スペース区切り）
- `--top-k`: 上位何件を表示するか（デフォルト: 3）

---

## パフォーマンス

### 初回実行（モデルダウンロード含む）
- 約 6-7 分
- ダウンロードサイズ: 約 500MB

### 2回目以降（キャッシュ使用）
- 約 3-5 秒
- キャッシュディレクトリ: `.cache/huggingface/`

### 使用リソース
- GPU使用時: VRAM 約 2GB
- CPU使用時: メモリ 約 4GB

---

## トラブルシューティング

### エラー: "GatedRepoError"
- 原因: HuggingFace トークンが設定されていない
- 解決策: `HF_TOKEN` 環境変数を設定

### エラー: "トークナイザーに BOS トークンが設定されていません"
- 原因: トークナイザの初期化に失敗
- 解決策: モデルを再ダウンロード（キャッシュを削除）

### 実行が遅い
- 原因: キャッシュが保存されていない
- 解決策: `-v "$(pwd)/.cache/huggingface:/app/.cache/huggingface"` でキャッシュをマウント

---

## 技術用語集

- **CLIP**: Contrastive Language-Image Pre-training（対照学習による画像-言語事前学習）
- **ゼロショット分類**: 学習データに含まれないクラスも分類できる手法
- **埋め込み空間**: 画像やテキストを数値ベクトルで表現する多次元空間
- **内積**: 2つのベクトルの類似度を測る計算方法
- **ソフトマックス**: スコアを確率（合計1.0）に変換する関数
- **トークン化**: テキストを小さな単位（トークン）に分割する処理
- **BOS**: Beginning of Sequence（シーケンスの開始を示す特殊トークン）
- **Vision Transformer (ViT)**: 画像をパッチに分割してTransformerで処理するモデル

---

## まとめ

このプログラムは、最先端のマルチモーダルAI技術（CLIP）を使用して、日本語で画像を分類できます。特徴は：

✅ **ゼロショット分類**: 学習していないカテゴリも分類可能
✅ **日本語対応**: 日本語のラベルで直接分類
✅ **高精度**: Stability AIの高品質なモデル
✅ **柔軟性**: 任意のラベルで分類可能

詳細な技術情報は、各関数のドキュメントとコメントを参照してください。
