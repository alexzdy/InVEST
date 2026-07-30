#!/usr/bin/env python3
"""Minimal LLaVA-1.5-7B inference and scoring entrypoint for MME."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Sequence


PERCEPTION_CATEGORIES = [
    "existence",
    "count",
    "position",
    "color",
    "posters",
    "celebrity",
    "scene",
    "landmark",
    "artwork",
    "OCR",
]
COGNITION_CATEGORIES = [
    "commonsense_reasoning",
    "numerical_calculation",
    "text_translation",
    "code_reasoning",
]
MME_SUFFIX = "\nAnswer the question using a single word or phrase."


def atomic_json_dump(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    os.replace(temporary, path)


def load_json_records(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, list):
        raise ValueError(f"Expected a JSON list in {path}")
    return payload


def parse_prediction(text: Any) -> str:
    """Use the yes/no normalization from the standard MME evaluator."""

    answer = str(text).lower().strip().replace(".", "")
    if answer in {"yes", "no"}:
        return answer
    if len(answer) == 1:
        return {"y": "yes", "n": "no"}.get(answer, "other")
    prefix = answer[:4]
    if "yes" in prefix:
        return "yes"
    if "no" in prefix:
        return "no"
    return "other"


def normalize_ground_truth(text: Any) -> str:
    answer = str(text).lower().strip().replace(".", "")
    if answer not in {"yes", "no"}:
        raise ValueError(f"MME ground truth must be yes/no, got {text!r}")
    return answer


def score_predictions(
    records: Sequence[Dict[str, Any]],
    strict_pairs: bool = True,
) -> Dict[str, Any]:
    """Aggregate MME accuracy and accuracy+ using paired question IDs."""

    grouped: Dict[str, Dict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    prediction_counts: Counter[str] = Counter()

    for record in records:
        category = str(record["category"])
        question_id = str(record["question_id"])
        prediction = parse_prediction(record.get("text", ""))
        target = normalize_ground_truth(record.get("gt_answer", ""))
        prediction_counts[prediction] += 1
        grouped[category][question_id].append(
            float(prediction == target)
        )

    category_scores: Dict[str, float] = {}
    invalid_pairs: List[Dict[str, Any]] = []
    valid_pairs = 0
    for category, questions in grouped.items():
        pair_scores: List[float] = []
        for question_id, correctness in questions.items():
            if len(correctness) != 2:
                invalid = {
                    "category": category,
                    "question_id": question_id,
                    "records": len(correctness),
                }
                invalid_pairs.append(invalid)
                if strict_pairs:
                    raise ValueError(
                        "MME requires two complementary questions per "
                        f"category/question_id; got {invalid}"
                    )
                continue
            accuracy = 100.0 * sum(correctness) / 2.0
            accuracy_plus = (
                100.0 if sum(correctness) == 2.0 else 0.0
            )
            pair_scores.append(accuracy + accuracy_plus)
            valid_pairs += 1
        category_scores[category] = (
            sum(pair_scores) / len(pair_scores) if pair_scores else 0.0
        )

    perception = sum(
        category_scores.get(category, 0.0)
        for category in PERCEPTION_CATEGORIES
    )
    cognition = sum(
        category_scores.get(category, 0.0)
        for category in COGNITION_CATEGORIES
    )
    return {
        "evaluator": "MME paired accuracy + accuracy_plus",
        "num_records": len(records),
        "valid_pairs": valid_pairs,
        "invalid_pairs": invalid_pairs,
        "prediction_counts": {
            key: prediction_counts.get(key, 0)
            for key in ("yes", "no", "other")
        },
        "perception_total": perception,
        "cognition_total": cognition,
        "total_score": perception + cognition,
        "category_scores": category_scores,
    }


def print_scores(scores: Dict[str, Any]) -> None:
    print("\nMME category scores")
    for category in PERCEPTION_CATEGORIES + COGNITION_CATEGORIES:
        value = scores["category_scores"].get(category)
        print(f"  {category:25s} {'MISSING' if value is None else f'{value:.2f}'}")
    print("\nMME summary")
    print(f"  records:     {scores['num_records']}")
    print(f"  valid pairs: {scores['valid_pairs']}")
    print(f"  perception:  {scores['perception_total']:.2f}")
    print(f"  cognition:   {scores['cognition_total']:.2f}")
    print(f"  total:       {scores['total_score']:.2f}")


def parquet_files(dataset_path: Path) -> List[str]:
    candidates = sorted(dataset_path.glob("data/*.parquet"))
    if not candidates:
        candidates = sorted(dataset_path.glob("*.parquet"))
    if not candidates:
        raise FileNotFoundError(
            f"No Parquet files found in {dataset_path} or its data/ directory"
        )
    return [str(path) for path in candidates]


def get_field(
    example: Dict[str, Any],
    names: Sequence[str],
    default: Any = None,
) -> Any:
    for name in names:
        if name in example and example[name] is not None:
            return example[name]
    return default


def to_rgb_image(value: Any):
    from PIL import Image

    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if isinstance(value, dict):
        if value.get("bytes") is not None:
            return Image.open(BytesIO(value["bytes"])).convert("RGB")
        if value.get("path") is not None:
            return Image.open(value["path"]).convert("RGB")
    if isinstance(value, bytes):
        return Image.open(BytesIO(value)).convert("RGB")
    if isinstance(value, (str, Path)):
        return Image.open(value).convert("RGB")
    raise TypeError(f"Unsupported image value: {type(value)!r}")


def format_question(question: Any) -> str:
    text = str(question).strip()
    text = text.replace(" Please answer yes or no.", "")
    return text + MME_SUFFIX


def resolve_attention_backend(requested: str, torch_version: str) -> str:
    if requested != "auto":
        return requested
    from packaging.version import parse

    return "sdpa" if parse(torch_version) >= parse("2.1.2") else "eager"


def load_llava(model_path: str, device: str, attention_backend: str):
    from llava.mm_utils import get_model_name_from_path
    from llava.model.builder import load_pretrained_model

    model_name = get_model_name_from_path(model_path)
    attempts = [
        {"device_map": device, "attn_implementation": attention_backend},
        {"device_map": device},
        {},
    ]
    last_error: Exception | None = None
    for extra in attempts:
        try:
            return load_pretrained_model(
                model_path=model_path,
                model_base=None,
                model_name=model_name,
                **extra,
            )
        except TypeError as error:
            last_error = error
    if last_error is None:
        raise RuntimeError("Unable to load the LLaVA checkpoint")
    raise last_error


def run_inference(args: argparse.Namespace, predictions_path: Path) -> None:
    import torch
    from datasets import load_dataset
    from tqdm import tqdm

    from invest import METHOD_VERSION, patch_llava_generate
    from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
    from llava.conversation import conv_templates
    from llava.mm_utils import process_images, tokenizer_image_token
    from llava.utils import disable_torch_init

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required for LLaVA-1.5-7B inference")

    disable_torch_init()
    attention_backend = resolve_attention_backend(
        args.attn_implementation,
        torch.__version__,
    )
    files = parquet_files(Path(args.dataset_path).expanduser())
    dataset = load_dataset(
        "parquet",
        data_files={"test": files},
        split="test",
    )

    tokenizer, model, image_processor, _ = load_llava(
        args.model_path,
        args.device,
        attention_backend,
    )
    model.eval()
    model = patch_llava_generate(model, tokenizer)

    existing: Dict[int, Dict[str, Any]] = {}
    if args.resume and predictions_path.exists():
        existing = {
            int(record["dataset_index"]): record
            for record in load_json_records(predictions_path)
        }
        print(f"Resuming from {len(existing)} saved predictions")

    indices = list(range(len(dataset)))
    if args.limit > 0:
        indices = indices[: args.limit]

    print(
        f"method={METHOD_VERSION} model={args.model_path} "
        f"samples={len(indices)} attention={attention_backend}"
    )
    for completed, index in enumerate(
        tqdm(indices, desc="MME"),
        start=1,
    ):
        if index in existing:
            continue
        example = dataset[index]
        raw_question = get_field(
            example,
            ("question", "text", "prompt"),
        )
        image_value = get_field(example, ("image", "img"))
        if raw_question is None or image_value is None:
            raise KeyError(
                f"Missing question/image in dataset row {index}: "
                f"{list(example.keys())}"
            )

        context = format_question(raw_question)
        image = to_rgb_image(image_value)
        image_sizes = [image.size]
        image_tensor = process_images(
            [image],
            image_processor,
            model.config,
        )
        if isinstance(image_tensor, list):
            image_tensor = [
                item.to(
                    device=args.device,
                    dtype=torch.float16,
                    non_blocking=True,
                )
                for item in image_tensor
            ]
        else:
            image_tensor = image_tensor.to(
                device=args.device,
                dtype=torch.float16,
                non_blocking=True,
            )

        question = DEFAULT_IMAGE_TOKEN + "\n" + context
        conversation = conv_templates[args.conv_mode].copy()
        conversation.append_message(conversation.roles[0], question)
        conversation.append_message(conversation.roles[1], None)
        prompt = conversation.get_prompt()

        input_ids = tokenizer_image_token(
            prompt,
            tokenizer,
            IMAGE_TOKEN_INDEX,
            return_tensors="pt",
        ).unsqueeze(0).to(args.device)
        pad_token_id = (
            tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id
        )
        attention_mask = input_ids.ne(pad_token_id)

        with torch.inference_mode():
            output_ids = model.generate(
                input_ids,
                attention_mask=attention_mask,
                pad_token_id=pad_token_id,
                images=image_tensor,
                image_sizes=image_sizes,
                do_sample=False,
                num_beams=1,
                max_new_tokens=args.max_new_tokens,
                use_cache=True,
            )
        prediction = tokenizer.batch_decode(
            output_ids,
            skip_special_tokens=True,
        )[0].strip()

        question_id = get_field(
            example,
            ("question_id", "id"),
            f"mme_{index:06d}",
        )
        existing[index] = {
            "question_id": str(question_id),
            "dataset_index": index,
            "category": str(
                get_field(
                    example,
                    ("category", "task", "sub_task"),
                    "unknown",
                )
            ),
            "gt_answer": get_field(
                example,
                ("answer", "gt_answer", "label"),
            ),
            "text": prediction,
        }

        if args.save_every > 0 and completed % args.save_every == 0:
            atomic_json_dump(
                [existing[key] for key in sorted(existing)],
                predictions_path,
            )

    atomic_json_dump(
        [existing[key] for key in sorted(existing) if key in indices],
        predictions_path,
    )
    print(f"Saved predictions to {predictions_path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run and score InVEST on MME with LLaVA-1.5-7B.",
    )
    parser.add_argument(
        "--model-path",
        default="liuhaotian/llava-v1.5-7b",
        help="Hugging Face model ID or a local checkpoint directory.",
    )
    parser.add_argument(
        "--dataset-path",
        default="data/MME",
        help="Local lmms-lab/MME directory containing Parquet shards.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/mme",
        help="Directory for predictions.json and scores.json.",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--conv-mode", default="vicuna_v1")
    parser.add_argument(
        "--attn-implementation",
        default="auto",
        choices=("auto", "sdpa", "eager"),
    )
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument(
        "--limit",
        type=int,
        default=-1,
        help="Use a positive value for a small smoke test.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Continue from an existing predictions.json.",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Skip inference and score the existing predictions.json.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir).expanduser()
    predictions_path = output_dir / "predictions.json"
    scores_path = output_dir / "scores.json"

    if not args.score_only:
        run_inference(args, predictions_path)
    if not predictions_path.exists():
        raise FileNotFoundError(predictions_path)

    records = load_json_records(predictions_path)
    strict_pairs = args.limit < 0
    scores = score_predictions(records, strict_pairs=strict_pairs)
    atomic_json_dump(scores, scores_path)
    print_scores(scores)
    print(f"Saved scores to {scores_path}")


if __name__ == "__main__":
    main()
