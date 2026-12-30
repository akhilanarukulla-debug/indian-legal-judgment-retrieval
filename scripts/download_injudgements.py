"""Step 1: download OpenNyAI's InJudgements dataset to data/raw/injudgements/ (Git-ignored).

Before running: log in to Hugging Face, open the InJudgements_dataset page, accept the
conditions, and put a read token in .env as HF_TOKEN. Safe to re-run: finished files are
checked and kept, and interrupted downloads resume.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.services.injudgements_dataset import InJudgementsUnavailable, download


def main() -> int:
    try:
        manifest = download(progress=lambda msg: print(msg, file=sys.stderr, flush=True))
    except InJudgementsUnavailable as exc:
        print(f"Download failed: {exc}", file=sys.stderr)
        return 2
    print(f"Done: {manifest['total_rows']} rows in {len(manifest['parts'])} split(s).")
    print("Next: python scripts/inspect_injudgements.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
