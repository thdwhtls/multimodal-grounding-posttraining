import argparse
import json
from pathlib import Path

from PIL import Image

from src.utils import ensure_dir, read_jsonl
from src.vlm_grounding import safe_json_dump, score_task_prediction, summarize_task_scores, task_record_to_text


def maybe_load_model(model_name: str, adapter_path: str | None = None):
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
        raise RuntimeError("Failed to load VLM for evaluation: " + " | ".join(errors))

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


def generate_prediction(model, processor, row: dict, max_new_tokens: int):
    image = Image.open(row["image_path"]).convert("RGB")
    prompt = task_record_to_text(row)
    text = build_vlm_prompt(processor, image, prompt)
    inputs = processor(text=text, images=image, return_tensors="pt")
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}
    generated = model.generate(**inputs, max_new_tokens=max_new_tokens)
    # Decode only newly generated tokens so the prompt is not mixed into the prediction.
    input_len = inputs["input_ids"].shape[-1] if "input_ids" in inputs else 0
    new_tokens = generated[:, input_len:] if input_len else generated
    pred_text = processor.batch_decode(new_tokens, skip_special_tokens=True)[0]
    return pred_text.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--model_name_or_path", default=None)
    ap.add_argument("--adapter_path", default=None)
    ap.add_argument("--existing_predictions", default=None)
    ap.add_argument("--variant_name", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    args = ap.parse_args()

    rows = read_jsonl(args.dataset)
    ensure_dir(args.output_dir)
    out_dir = Path(args.output_dir)

    if args.existing_predictions:
        pred_rows = read_jsonl(args.existing_predictions)
        pred_map = {r["source_id"]: r for r in pred_rows}
        scored = []
        for row in rows:
            pred = pred_map[row["source_id"]]["prediction"]
            scored.append({**row, **score_task_prediction(row, pred), "variant_name": args.variant_name})
    else:
        if not args.model_name_or_path:
            raise SystemExit("--model_name_or_path is required unless --existing_predictions is provided.")
        model, processor = maybe_load_model(args.model_name_or_path, args.adapter_path)
        scored = []
        for row in rows:
            pred = generate_prediction(model, processor, row, args.max_new_tokens)
            scored.append({**row, **score_task_prediction(row, pred), "variant_name": args.variant_name})

    pred_out = out_dir / f"{args.variant_name}_predictions.jsonl"
    with open(pred_out, "w", encoding="utf-8") as f:
        for row in scored:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    metrics = summarize_task_scores(scored)
    safe_json_dump(out_dir / f"{args.variant_name}_metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
