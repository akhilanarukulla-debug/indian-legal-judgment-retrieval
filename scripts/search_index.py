"""Search the FAISS index from the command line and show the matching judgments.

  python scripts/search_index.py "right to privacy and phone tapping" -k 5
  python scripts/search_index.py --file path/to/judgment.txt     # find similar judgments
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.services.judgment_store import StoreUnavailable, get_collection
from backend.services.vector_index import DEFAULT_INDEX_DIR, JudgmentIndex, SentenceTransformerEmbedder


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("query", nargs="?", help="search text")
    parser.add_argument("--file", type=Path, help="use a text file as the query")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX_DIR)
    args = parser.parse_args()
    query = args.file.read_text(encoding="utf-8") if args.file else args.query
    if not query:
        parser.error("give a query or --file")
    index = JudgmentIndex.load(args.index)
    hits = index.search(query, SentenceTransformerEmbedder(index.meta["model"]), k=args.k)
    try:
        collection = get_collection()
        docs = {d["_id"]: d for d in collection.find({"_id": {"$in": [h.case_id for h in hits]}},
                                                      {"title": 1, "court": 1, "date": 1, "source_url": 1, "text": 1})}
    except StoreUnavailable:
        docs = {}
        print("(MongoDB not reachable: showing IDs only)", file=sys.stderr)
    for rank, h in enumerate(hits, 1):
        d = docs.get(h.case_id, {})
        print(f"\n{rank}. {h.case_id}  score {h.score:.3f}")
        for label in ("title", "court", "date", "source_url"):
            if d.get(label):
                print(f"   {label}: {d[label]}")
        if d.get("text"):
            print("   matched passage:", " ".join(d["text"][h.start:h.end].split())[:300], "...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
