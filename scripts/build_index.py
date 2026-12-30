"""Step 3: chunk the judgments in MongoDB, embed them, and build the FAISS index.

Start small to check everything works, then build the full index:
  python scripts/build_index.py --limit 500
  python scripts/build_index.py --all

The index goes to data/processed/faiss/injudgements/ (Git-ignored). The first run downloads
the embedding model (about 90 MB for the default). A full build runs on CPU and can take a
while; --max-chunks caps very long judgments if you need it faster.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.services.judgment_store import StoreUnavailable, get_collection, iter_judgments
from backend.services.vector_index import DEFAULT_INDEX_DIR, DEFAULT_MODEL, SentenceTransformerEmbedder, build_index


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    size = parser.add_mutually_exclusive_group()
    size.add_argument("--limit", type=int, default=500, help="number of judgments (default 500)")
    size.add_argument("--all", action="store_true", help="index every judgment")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--words", type=int, default=180, help="words per chunk")
    parser.add_argument("--overlap", type=int, default=30, help="words shared between neighbouring chunks")
    parser.add_argument("--max-chunks", type=int, default=None, help="cap chunks per judgment")
    parser.add_argument("--out", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--device", default="cpu", help="cpu or cuda")
    args = parser.parse_args()
    try:
        collection = get_collection()
    except StoreUnavailable as exc:
        print(exc, file=sys.stderr)
        return 2
    embedder = SentenceTransformerEmbedder(args.model, device=args.device)
    started = time.time()

    def progress(judgments: int, chunks: int) -> None:
        if judgments % 50 == 0:
            print(f"{judgments} judgments, {chunks} chunks, {time.time() - started:.0f}s", file=sys.stderr, flush=True)

    meta = build_index(iter_judgments(collection, None if args.all else args.limit), embedder, args.out,
                       args.words, args.overlap, args.max_chunks, progress=progress)
    print(f"Built index: {meta['judgments']} judgments, {meta['chunks']} chunks, model {meta['model']}, "
          f"{time.time() - started:.0f}s. Saved to {args.out}")
    print('Try it: python scripts/search_index.py "anticipatory bail in dowry harassment cases"')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
