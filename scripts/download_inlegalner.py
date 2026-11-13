"""Download the approved InLegalNER Parquet splits to ignored local storage."""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from backend.services.inlegalner_dataset import DatasetUnavailable, download_dataset


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=("train", "dev", "test"), default=["train", "dev", "test"])
    args = parser.parse_args()

    def show_progress(state: dict) -> None:
        print(
            f"Verified {state['split']}/{state['file']}: {state['verified_file_rows']} rows, "
            f"{state['file_bytes']} bytes; split total {state['verified_split_rows']} rows",
            file=sys.stderr,
            flush=True,
        )

    try:
        print(json.dumps(download_dataset(args.splits, progress_callback=show_progress), ensure_ascii=False, indent=2))
    except DatasetUnavailable as exc:
        print(f"Dataset download unavailable: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
