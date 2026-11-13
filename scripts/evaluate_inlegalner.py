"""Run resumable strict NER evaluation against one InLegalNER split."""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.services.inlegalner_dataset import DatasetUnavailable
from backend.services.ner_evaluation import evaluate_ner
from backend.services.opennyai_service import OpenNyAIUnavailable


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "dev", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=4, help="OpenNyAI texts per batch (1-32; default: 4)")
    parser.add_argument("--force", action="store_true", help="Ignore cached predictions and run inference again")
    args = parser.parse_args()

    def show_progress(state: dict) -> None:
        total = state.get("total_records")
        total_text = str(total) if total is not None else "?"
        print(
            f"\r{state.get('status', 'running')}: {state.get('processed_records', 0)}/{total_text} records "
            f"(inferred this run: {state.get('inferred_records', 0)})",
            end="\n" if state.get("status") in {"completed", "failed"} else "",
            file=sys.stderr,
            flush=True,
        )

    try:
        report = evaluate_ner(split=args.split, batch_size=args.batch_size, force=args.force, progress_callback=show_progress)
    except (DatasetUnavailable, OpenNyAIUnavailable, ValueError) as exc:
        print(f"NER evaluation unavailable: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
