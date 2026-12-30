"""Show the downloaded columns and how the first few rows normalize.

Run this once after downloading. Check that 'field_map' points at the right columns
(text, url, court and so on). If a field shows None but the column exists under another
name, add that name to the matching list in backend/services/judgment_schema.py.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.services.injudgements_dataset import InJudgementsUnavailable, column_summary, iter_rows
from backend.services.judgment_schema import JudgmentSchemaError, normalize_row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=3)
    args = parser.parse_args()
    try:
        print("Columns:")
        print(json.dumps(column_summary(), indent=2))
        for n, (source, index, row) in enumerate(iter_rows()):
            if n >= args.rows:
                break
            print(f"\n--- Row {index} from {source}")
            print({k: (v[:80] + "...") if isinstance(v, str) and len(v) > 80 else v for k, v in row.items()})
            try:
                rec = normalize_row(row, source=source, row_index=index)
                print("Normalized:", json.dumps({k: rec[k] for k in ("case_id", "title", "court", "case_type", "date", "text_chars", "field_map")}, indent=2))
            except JudgmentSchemaError as exc:
                print("Could not normalize:", exc)
    except InJudgementsUnavailable as exc:
        print(exc, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
