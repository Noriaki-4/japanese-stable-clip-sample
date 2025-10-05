from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Iterable, Tuple

import torch
from huggingface_hub import HfFolder
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError
from PIL import Image
from transformers import AutoImageProcessor, AutoModel, AutoTokenizer
from transformers.configuration_utils import PretrainedConfig


def _ensure_safe_config_repr() -> None:
    if getattr(PretrainedConfig, "_factory_safe_repr", False):
        return

    original_repr = PretrainedConfig.__repr__

    def safe_repr(self: PretrainedConfig) -> str:  # type: ignore[override]
        try:
            keys = ", ".join(sorted(self.to_dict().keys()))
            return f"{self.__class__.__name__}({keys})"
        except Exception:
            return f"{self.__class__.__name__}(...)"

    PretrainedConfig.__repr__ = safe_repr  # type: ignore[assignment]
    PretrainedConfig._factory_safe_repr = True  # type: ignore[attr-defined]
    PretrainedConfig._factory_original_repr = original_repr  # type: ignore[attr-defined]


MODEL_ID = "stabilityai/japanese-stable-clip-vit-l-16"
REVISION: str | None = None


def load_image(image_path: Path) -> Image.Image:
    image = Image.open(image_path)
    return image.convert("RGB")


def _basic_clean(text: str) -> str:
    import html

    cleaned = html.unescape(html.unescape(text))
    return cleaned.strip()


def _whitespace_clean(text: str) -> str:
    import re

    return re.sub(r"\s+", " ", text).strip()


def _tokenize_labels(tokenizer: AutoTokenizer, labels: Iterable[str]) -> dict[str, torch.Tensor]:
    cleaned = [_whitespace_clean(_basic_clean(label)) for label in labels]
    max_len = getattr(tokenizer, "model_max_length", 77)
    max_len = max(2, max_len)

    encoded = tokenizer(
        cleaned,
        max_length=max_len - 1,
        padding="max_length",
        truncation=True,
        add_special_tokens=False,
    )

    bos = tokenizer.bos_token_id
    if bos is None:
        raise RuntimeError("トークナイザーに BOS トークンが設定されていません。")

    input_ids = []
    attention_masks = []
    position_ids = []

    for ids, mask in zip(encoded["input_ids"], encoded["attention_mask"]):
        input_ids.append([bos] + ids)
        attention_masks.append([1] + mask)
        position_ids.append(list(range(len(input_ids[-1]))))

    input_tensor = torch.tensor(input_ids, dtype=torch.long)
    mask_tensor = torch.tensor(attention_masks, dtype=torch.long)
    position_tensor = torch.tensor(position_ids, dtype=torch.long)

    return {
        "input_ids": input_tensor,
        "attention_mask": mask_tensor,
        "position_ids": position_tensor,
    }


def load_pipeline() -> Tuple[AutoImageProcessor, AutoTokenizer, AutoModel, torch.device]:
    _ensure_safe_config_repr()
    auth_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN") or HfFolder.get_token()
    auth_kwargs = {}
    if auth_token:
        auth_kwargs["token"] = auth_token

    try:
        processor_kwargs = dict(auth_kwargs)
        model_kwargs = dict(auth_kwargs)
        if REVISION:
            processor_kwargs["revision"] = REVISION
            model_kwargs["revision"] = REVISION

        processor = AutoImageProcessor.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            **processor_kwargs,
        )
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID,
            **processor_kwargs,
        )
        model = AutoModel.from_pretrained(
            MODEL_ID,
            trust_remote_code=True,
            **model_kwargs,
        )
    except GatedRepoError as exc:
        raise RuntimeError(
            "指定されたモデルはアクセス制限付きです。Hugging Face での承認とトークン設定を確認してください。"
        ) from exc
    except HfHubHTTPError as exc:
        raise RuntimeError(f"モデルのダウンロードに失敗しました: {exc}") from exc
    except OSError as exc:
        raise RuntimeError(
            "モデル取得時にエラーが発生しました。Hugging Face のアクセス権限とトークンを確認してください。"
            f" (詳細: {exc})"
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    return processor, tokenizer, model, device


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

    image_inputs = processor(images=image, return_tensors="pt")
    text_inputs = _tokenize_labels(tokenizer, label_list)

    image_tensors = {k: v.to(device) if torch.is_tensor(v) else v for k, v in image_inputs.items()}
    text_tensors = {k: v.to(device) if torch.is_tensor(v) else v for k, v in text_inputs.items()}

    with torch.no_grad():
        image_features = model.get_image_features(**image_tensors)
        text_features = model.get_text_features(**text_tensors)
        logits = (100.0 * image_features @ text_features.T)
        probs = logits.softmax(dim=-1).squeeze(0).cpu()

    return sorted(zip(label_list, probs.tolist()), key=lambda item: item[1], reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Classify an image with Japanese Stable CLIP")
    parser.add_argument("image", type=Path, help="Path to the input image file")
    parser.add_argument(
        "--labels",
        nargs="+",
        required=True,
        help="Japanese labels to compare (e.g. --labels 猫 犬 風景)",
    )
    parser.add_argument("--top-k", dest="top_k", type=int, default=3, help="Number of top predictions to display")
    args = parser.parse_args()

    try:
        image_processor, tokenizer, model, device = load_pipeline()
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        print("huggingface-cli login で認証し、HF_TOKEN を環境変数に設定することで解決できます。", file=sys.stderr)
        sys.exit(1)

    ranked = rank_labels(args.image, args.labels, image_processor, tokenizer, model, device)

    print(f"Image: {args.image}")
    print("Top predictions:")
    for label, score in ranked[: args.top_k]:
        print(f"  {score:.4f}  {label}")

    if ranked:
        print(f"Predicted label: {ranked[0][0]}")


if __name__ == "__main__":
    main()
