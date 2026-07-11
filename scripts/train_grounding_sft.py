import argparse
import inspect
import json
import math
from pathlib import Path

import torch
from PIL import Image
import yaml

from src.utils import ensure_dir, read_jsonl, set_seed
from src.vlm_grounding import safe_json_dump, task_record_to_text, task_type_counts


def load_model_and_processor(model_name: str, load_in_4bit: bool):
    from transformers import AutoProcessor, BitsAndBytesConfig

    model_kwargs = {}
    if load_in_4bit:
        model_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True)
        model_kwargs["device_map"] = "auto"

    processor = AutoProcessor.from_pretrained(model_name)
    model = None
    errors = []
    try:
        from transformers import Qwen2_5_VLForConditionalGeneration

        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, **model_kwargs)
    except Exception as exc:
        errors.append(str(exc))
    if model is None:
        try:
            from transformers import AutoModelForVision2Seq

            model = AutoModelForVision2Seq.from_pretrained(model_name, **model_kwargs)
        except Exception as exc:
            errors.append(str(exc))
    if model is None:
        raise RuntimeError("Unable to load a vision-language model class for Qwen2.5-VL. Errors: " + " | ".join(errors))
    return model, processor


def apply_lora(model, cfg):
    from peft import LoraConfig, get_peft_model

    lora_cfg = LoraConfig(
        r=cfg["model"]["lora_rank"],
        lora_alpha=cfg["model"]["lora_alpha"],
        lora_dropout=cfg["model"]["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, lora_cfg)
    if cfg["model"].get("freeze_vision_tower", True):
        for name, param in model.named_parameters():
            if "visual" in name or "vision" in name or "image" in name:
                param.requires_grad = False
    return model


def resolve_config(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def maybe_slice(rows: list[dict], max_samples):
    if max_samples is None:
        return rows
    return rows[: int(max_samples)]


class GroundingSFTDataset:
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        return self.rows[idx]


class GroundingCollator:
    def __init__(self, processor):
        self.processor = processor

    def _format_messages(self, image, prompt: str, answer: str | None = None, add_generation_prompt: bool = False):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        if answer is not None:
            messages.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
        if hasattr(self.processor, "apply_chat_template"):
            return self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)
        if answer is None:
            return f"<image>\nUser: {prompt}\nAssistant:"
        return f"<image>\nUser: {prompt}\nAssistant: {answer}"

    def __call__(self, batch: list[dict]):
        texts = []
        prefix_texts = []
        images = []
        for row in batch:
            prompt = task_record_to_text(row)
            answer = row.get("answer", "")
            image = Image.open(row["image_path"]).convert("RGB")
            texts.append(self._format_messages(image, prompt, answer=answer, add_generation_prompt=False))
            prefix_texts.append(self._format_messages(image, prompt, answer=None, add_generation_prompt=True))
            images.append(image)
        enc = self.processor(text=texts, images=images, return_tensors="pt", padding=True)
        labels = enc["input_ids"].clone()
        pad_token_id = getattr(self.processor.tokenizer, "pad_token_id", None) if hasattr(self.processor, "tokenizer") else None
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100
        prefix_lengths = []
        for prefix_text, image in zip(prefix_texts, images):
            prefix_enc = self.processor(text=prefix_text, images=image, return_tensors="pt", padding=False)
            prefix_lengths.append(prefix_enc["input_ids"].shape[-1])
        attention_mask = enc.get("attention_mask")
        for i, prefix_len in enumerate(prefix_lengths):
            if attention_mask is not None:
                nonpad_positions = attention_mask[i].nonzero(as_tuple=True)[0]
                start = int(nonpad_positions[0].item()) if len(nonpad_positions) else 0
            else:
                start = 0
            labels[i, start : min(labels.shape[-1], start + prefix_len)] = -100
        enc["labels"] = labels
        return enc


def build_training_arguments(TrainingArguments, cfg):
    """Build TrainingArguments across transformers versions.

    Recent transformers releases renamed `evaluation_strategy` to
    `eval_strategy`, while older releases only accept the former. Inspect the
    installed signature so the same script works on both server environments.
    """
    kwargs = {
        "output_dir": cfg["training"]["output_dir"],
        "per_device_train_batch_size": cfg["training"]["batch_size"],
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": cfg["training"]["gradient_accumulation_steps"],
        "learning_rate": float(cfg["training"]["learning_rate"]),
        "num_train_epochs": cfg["training"]["num_train_epochs"],
        "bf16": str(cfg["model"].get("bnb_4bit_compute_dtype", "")).lower() == "bf16",
        "logging_steps": cfg["training"]["logging_steps"],
        "eval_steps": cfg["training"]["eval_steps"],
        "save_steps": cfg["training"]["save_steps"],
        "save_strategy": "steps",
        "remove_unused_columns": False,
        "report_to": [],
    }
    params = inspect.signature(TrainingArguments.__init__).parameters
    if "evaluation_strategy" in params:
        kwargs["evaluation_strategy"] = "steps"
    elif "eval_strategy" in params:
        kwargs["eval_strategy"] = "steps"
    else:
        print("[WARN] Installed transformers TrainingArguments has no evaluation/eval_strategy parameter; evaluation scheduling is left at default.")
    return TrainingArguments(**kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/qwen25vl_grounding_sft.yaml")
    ap.add_argument("--train_jsonl", default=None)
    ap.add_argument("--val_jsonl", default=None)
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--resume_from_checkpoint", default=None)
    ap.add_argument("--max_train_samples", type=int, default=None)
    ap.add_argument("--max_val_samples", type=int, default=None)
    args = ap.parse_args()

    cfg = resolve_config(args.config)
    cfg["data"]["train_jsonl"] = args.train_jsonl or cfg["data"]["train_jsonl"]
    cfg["data"]["val_jsonl"] = args.val_jsonl or cfg["data"]["val_jsonl"]
    cfg["training"]["output_dir"] = args.output_dir or cfg["training"]["output_dir"]
    cfg["training"]["resume_from_checkpoint"] = args.resume_from_checkpoint or cfg["training"].get("resume_from_checkpoint")
    if args.max_train_samples is not None:
        cfg["training"]["max_train_samples"] = args.max_train_samples
    if args.max_val_samples is not None:
        cfg["training"]["max_val_samples"] = args.max_val_samples

    set_seed(cfg["training"]["seed"])
    ensure_dir(cfg["training"]["output_dir"])

    train_rows = maybe_slice(read_jsonl(cfg["data"]["train_jsonl"]), cfg["training"].get("max_train_samples"))
    val_rows = maybe_slice(read_jsonl(cfg["data"]["val_jsonl"]), cfg["training"].get("max_val_samples"))

    model, processor = load_model_and_processor(cfg["model"]["model_name_or_path"], cfg["model"]["load_in_4bit"])
    model = apply_lora(model, cfg)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())

    manifest = {
        "train_rows": len(train_rows),
        "val_rows": len(val_rows),
        "train_task_counts": task_type_counts(train_rows),
        "val_task_counts": task_type_counts(val_rows),
        "trainable_parameters": trainable,
        "total_parameters": total,
        "trainable_ratio": trainable / max(1, total),
        "processor_class": processor.__class__.__name__,
    }
    safe_json_dump(Path(cfg["training"]["output_dir"]) / "train_manifest.json", manifest)
    safe_json_dump(Path(cfg["training"]["output_dir"]) / "resolved_config.json", cfg)

    if any(math.isnan(float(v)) for v in [cfg["training"]["learning_rate"]]):
        raise RuntimeError("Resolved config contains NaN.")

    from transformers import Trainer, TrainingArguments

    train_ds = GroundingSFTDataset(train_rows)
    val_ds = GroundingSFTDataset(val_rows)
    collator = GroundingCollator(processor)
    training_args = build_training_arguments(TrainingArguments, cfg)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )
    train_result = trainer.train(resume_from_checkpoint=cfg["training"].get("resume_from_checkpoint"))
    metrics = trainer.evaluate()
    if any(math.isnan(float(v)) for v in metrics.values() if isinstance(v, (int, float))):
        raise RuntimeError("NaN detected in evaluation metrics.")
    trainer.save_model(cfg["training"]["output_dir"])
    processor.save_pretrained(cfg["training"]["output_dir"])
    safe_json_dump(Path(cfg["training"]["output_dir"]) / "train_metrics.json", train_result.metrics)
    safe_json_dump(Path(cfg["training"]["output_dir"]) / "eval_metrics.json", metrics)
    print(json.dumps({"status": "trained", **manifest, "train_metrics": train_result.metrics, "eval_metrics": metrics}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
