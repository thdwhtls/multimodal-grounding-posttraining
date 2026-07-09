import argparse
import json

from src.metrics import breakdown, summarize_predictions
from src.utils import read_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--method", default=None, help="If the predictions file contains multiple methods (e.g. --rerank_mode all output), filter to this method's rows before computing breakdown.")
    ap.add_argument("--output", default=None)
    args = ap.parse_args()
    rows = read_jsonl(args.predictions)
    if args.method:
        rows = [r for r in rows if r.get("method") == args.method]
        if not rows:
            available = sorted({r.get("method") for r in read_jsonl(args.predictions)})
            raise SystemExit(f"No rows found for --method {args.method!r}. Available methods in file: {available}")
    result = {"_overall": summarize_predictions(rows), **breakdown(rows)}
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")



if __name__ == "__main__":
    main()