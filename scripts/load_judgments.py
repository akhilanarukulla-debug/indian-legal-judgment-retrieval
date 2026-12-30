"""Step 2: normalize the downloaded judgments and store them in MongoDB.

Needs a running MongoDB (local install, Docker, or MongoDB Atlas) and MONGODB_URI in .env.
Re-running is safe: judgments are matched by case_id and updated, not duplicated.

  python scripts/load_judgments.py --dry-run --limit 5   # check without MongoDB
  python scripts/load_judgments.py                       # load everything
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.services.injudgements_dataset import InJudgementsUnavailable, iter_rows
from backend.services.judgment_schema import JudgmentSchemaError, normalize_row
from backend.services.judgment_store import StoreUnavailable, get_collection, upsert_judgments


def normalized(limit: int | None, skipped: Counter):
    seen_ids = set()
    for n, (source, index, row) in enumerate(iter_rows()):
        if limit and n >= limit:
            break
        try:
            rec = normalize_row(row, source=source, row_index=index)
        except JudgmentSchemaError:
            skipped["no usable text"] += 1
            continue
        if rec["_id"] in seen_ids:
            skipped["duplicate case_id"] += 1
            continue
        seen_ids.add(rec["_id"])
        yield rec


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limit", type=int, help="only the first N rows")
    parser.add_argument("--dry-run", action="store_true", help="print normalized records instead of writing to MongoDB")
    args = parser.parse_args()
    skipped: Counter = Counter()
    try:
        if args.dry_run:
            count = 0
            for rec in normalized(args.limit or 5, skipped):
                count += 1
                print(json.dumps({**{k: rec[k] for k in ("case_id", "title", "court", "case_type", "date", "text_chars")}, "text_start": rec["text"][:150]}, ensure_ascii=False))
            print(f"{count} records normalized, skipped: {dict(skipped)}", file=sys.stderr)
            return 0
        stats = upsert_judgments(get_collection(), normalized(args.limit, skipped))
    except (InJudgementsUnavailable, StoreUnavailable) as exc:
        print(exc, file=sys.stderr)
        return 2
    print(f"Stored: {stats}. Skipped: {dict(skipped)}")
    print("Next: python scripts/build_index.py --limit 500")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
