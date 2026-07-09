import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw

from src.utils import ensure_dir, read_jsonl, set_seed, write_jsonl
from src.vlm_grounding import (
    box_prediction_task,
    candidate_selection_task,
    candidate_verification_tasks,
    check_no_image_leakage,
    mix_task_pools,
    safe_json_dump,
    task_type_counts,
)


def sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@lru_cache(maxsize=4096)
def resolve_image_path(image_path: str | None, image_id: str | int | None):
    candidates = []
    if image_path:
        candidates.append(Path(image_path))
        candidates.append(Path.cwd() / image_path)
    if image_id is not None:
        for root in [Path("data"), Path("data/processed"), Path("data/processed/images")]:
            candidates.append(root / f"{image_id}.jpg")
            candidates.append(root / f"{image_id}.png")
            candidates.append(root / f"{image_id}.jpeg")

    for path in candidates:
        if path.exists():
            return path

    search_roots = [Path("data"), Path("data/processed"), Path("data/processed/images")]
    if image_path:
        stem = Path(image_path).stem
        for root in search_roots:
            for ext in ("jpg", "png", "jpeg"):
                matches = list(root.rglob(f"{stem}.{ext}"))
                if matches:
                    return matches[0]

    if image_id is not None:
        stem = str(image_id)
        for root in search_roots:
            for ext in ("jpg", "png", "jpeg"):
                matches = list(root.rglob(f"{stem}.{ext}"))
                if matches:
                    return matches[0]
    return None


def draw_candidate_image(row: dict, output_path: Path, image_file: Path, highlight_idx: int | None = None):
    ensure_dir(output_path.parent)
    image = Image.open(image_file).convert("RGB")
    draw = ImageDraw.Draw(image)
    for idx, cand in enumerate(row.get("candidates") or [], start=1):
        box = cand.get("bbox_xyxy")
        if not box:
            continue
        color = "#f59e0b" if highlight_idx == idx else "#2563eb"
        draw.rectangle([float(v) for v in box], outline=color, width=4)
        x1, y1 = int(box[0]), int(box[1])
        draw.rectangle([x1, max(0, y1 - 18), x1 + 26, y1 + 6], fill=color)
        draw.text((x1 + 4, max(0, y1 - 17)), str(idx), fill="white")
    image.save(output_path, optimize=True, quality=90)


def convert_split(rows: list[dict], split_name: str, image_root: Path, seed: int):
    selection, box, verification = [], [], []
    skipped_missing_image = 0
    skipped_task_counts = {
        "candidate_selection": 0,
        "box_prediction": 0,
        "candidate_verification": 0,
    }
    for row in rows:
        resolved_image = resolve_image_path(row.get("image_path"), row.get("image_id"))
        if resolved_image is None:
            skipped_missing_image += 1
            if candidate_selection_task(row) is not None:
                skipped_task_counts["candidate_selection"] += 1
            skipped_task_counts["box_prediction"] += 1
            skipped_task_counts["candidate_verification"] += len(candidate_verification_tasks(row))
            continue

        selection_task = candidate_selection_task(row)
        if selection_task is not None:
            img_path = image_root / split_name / "selection" / f"{row['id']}.jpg"
            draw_candidate_image(row, img_path, resolved_image)
            selection_task["image_path"] = str(img_path)
            selection.append(selection_task)
        bp = box_prediction_task(row)
        box.append(bp)
        for verify in candidate_verification_tasks(row):
            img_path = image_root / split_name / "verification" / f"{verify['source_id'].replace('::', '_')}.jpg"
            draw_candidate_image(row, img_path, resolved_image, verify["metadata"]["candidate_index"])
            verify["image_path"] = str(img_path)
            verification.append(verify)
    mixed = mix_task_pools(selection, box, verification, seed=seed)
    stats = {
        "candidate_selection": len(selection),
        "box_prediction": len(box),
        "candidate_verification": len(verification),
        "skipped_missing_image_rows": skipped_missing_image,
        "skipped_missing_image_tasks": skipped_task_counts,
    }
    return mixed, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_cache", default="data/outputs/cache_refcoco_unc_train_2000/union_adaptive_rerank_predictions.jsonl")
    ap.add_argument("--val_cache", default="data/outputs/rerank_adaptive_500.jsonl")
    ap.add_argument("--testA_cache", default="data/outputs/holdout_refcoco_unc_testA/union_adaptive_rerank_predictions.jsonl")
    ap.add_argument("--testB_cache", default="data/outputs/holdout_refcoco_unc_testB/union_adaptive_rerank_predictions.jsonl")
    ap.add_argument("--output_dir", default="data/processed/grounding_sft")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.output_dir)
    image_root = out_dir / "rendered"

    train_rows = read_jsonl(args.train_cache)
    val_rows = read_jsonl(args.val_cache)
    testA_rows = read_jsonl(args.testA_cache)
    testB_rows = read_jsonl(args.testB_cache)

    heldout_imgs = {r.get("image_id") for r in val_rows + testA_rows + testB_rows}
    filtered_train = [r for r in train_rows if r.get("image_id") not in heldout_imgs]

    train_data, train_source_counts = convert_split(filtered_train, "train", image_root, args.seed)
    val_data, val_source_counts = convert_split(val_rows, "val", image_root, args.seed)
    testA_data, testA_source_counts = convert_split(testA_rows, "testA", image_root, args.seed)
    testB_data, testB_source_counts = convert_split(testB_rows, "testB", image_root, args.seed)

    write_jsonl(out_dir / "train.jsonl", train_data)
    write_jsonl(out_dir / "val.jsonl", val_data)
    write_jsonl(out_dir / "testA.jsonl", testA_data)
    write_jsonl(out_dir / "testB.jsonl", testB_data)

    manifest = {
        "seed": args.seed,
        "input_files": {
            "train_cache": {"path": args.train_cache, "sha256": sha256_of_file(args.train_cache)},
            "val_cache": {"path": args.val_cache, "sha256": sha256_of_file(args.val_cache)},
            "testA_cache": {"path": args.testA_cache, "sha256": sha256_of_file(args.testA_cache)},
            "testB_cache": {"path": args.testB_cache, "sha256": sha256_of_file(args.testB_cache)},
        },
        "split_leakage_check": {
            "train_vs_val_test": check_no_image_leakage(filtered_train, val_rows + testA_rows + testB_rows),
            "removed_train_rows_due_to_image_overlap": len(train_rows) - len(filtered_train),
        },
        "raw_row_counts": {
            "train_input": len(train_rows),
            "train_after_filter": len(filtered_train),
            "val": len(val_rows),
            "testA": len(testA_rows),
            "testB": len(testB_rows),
        },
        "task_source_counts": {
            "train": train_source_counts,
            "val": val_source_counts,
            "testA": testA_source_counts,
            "testB": testB_source_counts,
        },
        "final_task_counts": {
            "train": task_type_counts(train_data),
            "val": task_type_counts(val_data),
            "testA": task_type_counts(testA_data),
            "testB": task_type_counts(testB_data),
        },
    }
    safe_json_dump(out_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
