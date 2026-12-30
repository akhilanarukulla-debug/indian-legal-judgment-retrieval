"""Chunk-level FAISS index over judgments, with judgment-level search results.

Every chunk vector is L2-normalized, so inner product equals cosine similarity.
A judgment's score is its best-matching chunk. Files written to the index folder:
  index.faiss   the FAISS vectors (row i = chunk i)
  chunks.jsonl  one line per chunk: case_id, chunk index, character span
  meta.json     model name, dimension, chunk settings, counts
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol

import numpy as np

from backend.services.chunking import chunk_text

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_INDEX_DIR = Path(__file__).resolve().parents[2] / "data" / "processed" / "faiss" / "injudgements"


class Embedder(Protocol):
    name: str
    dim: int

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEmbedder:
    """Wraps sentence-transformers. Loads the model once; runs on CPU unless told otherwise."""

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str = "cpu", batch_size: int = 32) -> None:
        from sentence_transformers import SentenceTransformer
        self.name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device=device)
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                    convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(vectors, dtype="float32")


def _normalize(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype="float32")
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return v / norms


def build_index(
    judgments: Iterable[dict[str, Any]],
    embedder: Embedder,
    out_dir: Path = DEFAULT_INDEX_DIR,
    words_per_chunk: int = 180,
    overlap: int = 30,
    max_chunks_per_judgment: int | None = None,
    batch_chunks: int = 256,
    progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Embed every chunk of every judgment ({'case_id', 'text'}) and save the index."""
    import faiss
    out_dir.mkdir(parents=True, exist_ok=True)
    index = faiss.IndexFlatIP(embedder.dim)
    tmp_chunks = out_dir / "chunks.jsonl.tmp"
    n_judgments = n_chunks = 0
    pending_text: list[str] = []

    def flush() -> None:
        nonlocal pending_text
        if pending_text:
            index.add(_normalize(embedder.encode(pending_text)))
            pending_text = []

    with tmp_chunks.open("w", encoding="utf-8") as meta_out:
        for doc in judgments:
            chunks = chunk_text(doc["text"], words_per_chunk, overlap, max_chunks_per_judgment)
            if not chunks:
                continue
            n_judgments += 1
            for c in chunks:
                meta_out.write(json.dumps({"case_id": doc["case_id"], "chunk": c.index, "start": c.start, "end": c.end}) + "\n")
                pending_text.append(c.text)
                n_chunks += 1
                if len(pending_text) >= batch_chunks:
                    flush()
            if progress:
                progress(n_judgments, n_chunks)
        flush()
    if index.ntotal != n_chunks:
        raise RuntimeError(f"Index has {index.ntotal} vectors but {n_chunks} chunks were written.")
    faiss.write_index(index, str(out_dir / "index.faiss"))
    tmp_chunks.replace(out_dir / "chunks.jsonl")
    meta = {"model": embedder.name, "dim": embedder.dim, "metric": "cosine (inner product on normalized vectors)",
            "words_per_chunk": words_per_chunk, "overlap": overlap, "max_chunks_per_judgment": max_chunks_per_judgment,
            "judgments": n_judgments, "chunks": n_chunks, "built_unix": int(time.time())}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


@dataclass
class Hit:
    case_id: str
    score: float
    chunk: int
    start: int
    end: int


class JudgmentIndex:
    def __init__(self, index, chunks: list[dict[str, Any]], meta: dict[str, Any]) -> None:
        self.index, self.chunks, self.meta = index, chunks, meta

    @classmethod
    def load(cls, out_dir: Path = DEFAULT_INDEX_DIR) -> "JudgmentIndex":
        import faiss
        if not (out_dir / "index.faiss").is_file():
            raise FileNotFoundError(f"No index in {out_dir}. Run scripts/build_index.py first.")
        meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))
        with (out_dir / "chunks.jsonl").open(encoding="utf-8") as f:
            chunks = [json.loads(line) for line in f]
        return cls(faiss.read_index(str(out_dir / "index.faiss")), chunks, meta)

    def search(self, query: str, embedder: Embedder, k: int = 10, exclude: set[str] | None = None) -> list[Hit]:
        """Top-k judgments for the query. Long queries (a whole judgment) are chunked too."""
        if embedder.name != self.meta["model"]:
            raise ValueError(f"Index was built with {self.meta['model']} but the query embedder is {embedder.name}.")
        pieces = [c.text for c in chunk_text(query, self.meta["words_per_chunk"], self.meta["overlap"], 32)] or [query]
        vectors = _normalize(embedder.encode(pieces))
        depth = min(self.index.ntotal, max(k * 20, 50))
        scores, ids = self.index.search(vectors, depth)
        best: dict[str, Hit] = {}
        for row_scores, row_ids in zip(scores, ids):
            for score, idx in zip(row_scores, row_ids):
                if idx < 0:
                    continue
                c = self.chunks[idx]
                if exclude and c["case_id"] in exclude:
                    continue
                if c["case_id"] not in best or score > best[c["case_id"]].score:
                    best[c["case_id"]] = Hit(c["case_id"], float(score), c["chunk"], c["start"], c["end"])
        return sorted(best.values(), key=lambda h: h.score, reverse=True)[:k]
