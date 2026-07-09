import argparse

from tqdm import tqdm

from src.data import normalize_ref_list_samples, summarize_row
from src.utils import load_config, set_seed, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--dataset_name", default=None)
    ap.add_argument("--dataset_config", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--output", default=None)
    ap.add_argument("--images_dir", default=None)
    ap.add_argument("--debug_first_sample", action="store_true", help="Print first raw sample keys/types for adapting new HF dataset formats.")
    args = ap.parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get("seed", 42))
    dc = cfg["data"]
    name = args.dataset_name or dc["dataset_name"]
    config = args.dataset_config or dc.get("dataset_config")
    split = args.split or dc.get("split", "validation")
    limit = args.limit if args.limit is not None else dc.get("limit", 100)
    out = args.output or cfg["paths"]["subset_jsonl"]
    images_dir = args.images_dir or cfg["paths"]["images_dir"]
    try:
        from datasets import get_dataset_config_names, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependency 'datasets'. Install dependencies first, preferably with domestic mirror: "
            "bash scripts/install_deps_cn.sh"
        ) from exc
    try:
        available_configs = get_dataset_config_names(name)
    except Exception:
        available_configs = []
    if config and available_configs and config not in available_configs:
        fallback = "default" if "default" in available_configs else (available_configs[0] if available_configs else None)
        print(f"[WARN] Dataset config '{config}' not found for {name}. Available={available_configs}. Falling back to {fallback!r}.")
        config = fallback
    try:
        ds_dict = load_dataset(name, config) if config else load_dataset(name)
        available_splits = list(ds_dict.keys())
        if split not in available_splits:
            preferred = [
                "refcoco_unc_val",
                "refcocog_umd_val",
                "refcocog_google_val",
                "refcoco_google_val",
                "validation",
                "val",
                "train",
            ]
            fallback_split = next((s for s in preferred if s in available_splits), available_splits[0] if available_splits else None)
            print(f"[WARN] Split '{split}' not found for {name}. Available={available_splits}. Falling back to {fallback_split!r}.")
            split = fallback_split
        ds = ds_dict[split]
    except Exception as exc:
        tried = f"{name}/{config}" if config else name
        raise RuntimeError(
            f"Failed to load HF dataset {tried} split={split}. Available configs={available_configs}. "
            "Try --dataset_config default, --split refcoco_unc_val/refcocog_umd_val/refcoco_unc_testA, or adjust configs/default.yaml. "
            f"Original error: {exc}"
        )
    rows = []
    first_summary = None
    skipped = 0
    for idx, row in enumerate(tqdm(ds, desc="normalizing")):
        if idx == 0:
            first_summary = summarize_row(row)
            if args.debug_first_sample:
                print(f"[DEBUG] First raw sample summary: {first_summary}")
                refs = row.get("ref_list")
                if isinstance(refs, list) and refs:
                    first_ref = refs[0]
                    print(f"[DEBUG] ref_list[0] keys: {list(first_ref.keys()) if isinstance(first_ref, dict) else type(first_ref)}")
                    if isinstance(first_ref, dict):
                        print(f"[DEBUG] ref_list[0] full: {summarize_row(first_ref, max_value_len=400)}")
        items = normalize_ref_list_samples(row, idx, split, images_dir, dc)
        if items:
            rows.extend(items)
        else:
            skipped += 1
        if limit and len(rows) >= limit:
            rows = rows[:limit]
            break
    if not rows:
        raise RuntimeError(
            "Prepared 0 samples. The dataset loaded, but image/expression/bbox fields were not recognized. "
            f"Configured image candidates={dc.get('image_column_candidates')}, "
            f"expression candidates={dc.get('expression_column_candidates')}, "
            f"bbox candidates={dc.get('bbox_column_candidates')}. "
            f"First sample summary={first_summary}. "
            "Please send this summary back, or rerun with --debug_first_sample."
        )
    write_jsonl(out, rows)
    print(f"Wrote {len(rows)} samples to {out}; skipped={skipped}; images in {images_dir}")


if __name__ == "__main__":
    main()