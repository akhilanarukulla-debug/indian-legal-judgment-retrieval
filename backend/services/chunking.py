"""Split long judgments into overlapping word windows for embedding.

Most sentence-embedding models read only a few hundred tokens, while a judgment can run
to tens of thousands of words. Each chunk keeps its character offsets so a search hit can
point back to the exact passage, which the explanation step will use later.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"\S+")


@dataclass(frozen=True)
class Chunk:
    index: int
    start: int  # character offset in the judgment text
    end: int
    text: str


def chunk_text(text: str, words_per_chunk: int = 180, overlap: int = 30, max_chunks: int | None = None) -> list[Chunk]:
    if words_per_chunk <= 0 or not 0 <= overlap < words_per_chunk:
        raise ValueError("Need words_per_chunk > 0 and 0 <= overlap < words_per_chunk.")
    words = list(_WORD.finditer(text))
    if not words:
        return []
    step = words_per_chunk - overlap
    chunks: list[Chunk] = []
    for i, first in enumerate(range(0, len(words), step)):
        window = words[first:first + words_per_chunk]
        start, end = window[0].start(), window[-1].end()
        chunks.append(Chunk(i, start, end, text[start:end]))
        if first + words_per_chunk >= len(words) or (max_chunks and len(chunks) >= max_chunks):
            break
    return chunks
