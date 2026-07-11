import argparse
import json
import random
from pathlib import Path

from PIL import Image

from src.utils import ensure_dir, read_jsonl, set_seed
from src.vlm_grounding import decode_new_tokens, evaluate_rollout_acceptance, safe_json_dump, task_record_to_text


def load_vlm(model_name: str, adapter_path: str | None = None):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name)
    model = None
    errors = []
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, device_map="auto")
    except Exception as exc:
        errors.append(str(exc))
    if model is None:
        try:
            from transformers import AutoModelForVision2Seq

            model = AutoModelForVision2Seq.from_pretrained(model_name, device_map="auto")
        except Exception as exc:
            errors.append(str(exc))
    if model is None:
        raise RuntimeError("Failed to load rollout model: " + " | ".join(errors))
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_path)
    return model, processor


def build_vlm_prompt(processor, image, prompt: str) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if hasattr(processor, "apply_chat_template"):
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return f"<image>\nUser: {prompt}\nAssistant:"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model_name_or_path", required=True)
    ap.add_argument("--adapter_path", default=None)
    ap.add_argument("--output_jsonl", default="data/processed/grounding_selftrain/raw_rollouts.jsonl")
    ap.add_argument("--manifest_json", default="data/processed/grounding_selftrain/raw_rollouts_manifest.json")
    ap.add_argument("--num_rollouts", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_samples", type=int, default=None)
    args = ap.parse_args()

    set_seed(args.seed)
    rows = read_jsonl(args.dataset)
    if args.max_samples is not None:
        rows = rows[: args.max_samples]
    rows = [r for r in rows if r.get("task_type") in {"candidate_selection", "box_prediction"}]

    model, processor = load_vlm(args.model_name_or_path, args.adapter_path)
    ensure_dir(Path(args.output_jsonl).parent)
    outputs = []
    for row in rows:
        image = Image.open(row["image_path"]).convert("RGB")
        prompt = task_record_to_text(row)
        text = build_vlm_prompt(processor, image, prompt)
        inputs = processor(text=text, images=image, return_tensors="pt")
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
        generated = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=True,
            temperature=args.temperature,
            num_return_sequences=args.num_rollouts,
        )
        texts = decode_new_tokens(processor, generated, inputs)
        for i, text in enumerate(texts):
            accepted = evaluate_rollout_acceptance(row, text)
            outputs.append(
                {
                    "source_id": row["source_id"],
                    "task_type": row["task_type"],
                    "rollout_index": i,
                    "prompt": row["prompt"],
                    "prediction": text,
                    "seed": args.seed,
                    **accepted,
                }
            )
    with open(args.output_jsonl, "w", encoding="utf-8") as f:
        for row in outputs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    safe_json_dump(
        args.manifest_json,
        {
            "dataset": args.dataset,
            "model_name_or_path": args.model_name_or_path,
            "adapter_path": args.adapter_path,
            "num_prompts": len(rows),
            "num_rollouts": len(outputs),
            "temperature": args.temperature,
            "seed": args.seed,
        },
    )


if __name__ == "__main__":
    main()
