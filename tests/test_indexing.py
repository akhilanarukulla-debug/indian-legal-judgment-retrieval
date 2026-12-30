"""Offline tests for the indexing pipeline: no network, MongoDB server or model download."""
import hashlib
import re

import numpy as np
import pytest

from backend.services.chunking import chunk_text
from backend.services.judgment_schema import JudgmentSchemaError, case_id_for, clean_text, normalize_row
from backend.services.vector_index import JudgmentIndex, build_index

LONG = "word " * 300


class HashEmbedder:
    """Deterministic bag-of-words vectors, so texts sharing words score as similar."""
    name = "test-hash-embedder"
    dim = 64

    def encode(self, texts):
        out = np.zeros((len(texts), self.dim), dtype="float32")
        for i, t in enumerate(texts):
            for w in re.findall(r"[a-z]+", t.lower()):
                out[i, int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        return out


# ---- schema
def test_case_id_prefers_indiankanoon_doc_number():
    assert case_id_for("https://indiankanoon.org/doc/1766147/", 7, "x") == "ik:1766147"
    assert case_id_for(None, 7, "x") == "injud:7"
    assert case_id_for(None, None, "same text") == case_id_for(None, None, "same text")


def test_normalize_finds_named_fields_and_records_field_map():
    row = {"Text": "The appellant  argued\r\n\r\n\r\n\r\nthat " + LONG, "URL": "https://indiankanoon.org/doc/42/",
           "Court_Name_Normalized": "Supreme Court of India", "Case_Type": "criminal"}
    rec = normalize_row(row, source="default/train/x.parquet", row_index=3)
    assert rec["_id"] == rec["case_id"] == "ik:42"
    assert rec["court"] == "Supreme Court of India" and rec["case_type"] == "criminal"
    assert rec["field_map"]["text"] == "Text" and rec["field_map"]["url"] == "URL"
    assert "\n\n\n" not in rec["text"] and "  " not in rec["text"]


def test_normalize_real_injudgements_columns():
    row = {"Titles": "Maheshwar Mandal & Anr vs The State Of Bihar & Ors on 24 June, 2014",
           "Court_Name": "Patna High Court - Orders", "Cites": 5, "Cited_by": 9,
           "Doc_url": "https://indiankanoon.org/doc/154031036/", "Text": LONG, "Doc_size": 40125,
           "Case_Type": "Land&Property", "Court_Type": "High_Court", "Court_Name_Normalized": "Patna High Court"}
    rec = normalize_row(row, row_index=0)
    assert rec["case_id"] == "ik:154031036"
    assert rec["title"].startswith("Maheshwar Mandal") and rec["date"] == "2014-06-24"
    assert rec["court"] == "Patna High Court" and rec["court_type"] == "High_Court"
    assert rec["cites"] == 5 and rec["cited_by"] == 9 and rec["court_name_raw"] == "Patna High Court - Orders"
    assert rec["field_map"]["url"] == "Doc_url" and rec["field_map"]["date"] == "title"


def test_date_from_title_handles_missing_or_odd_dates():
    from backend.services.judgment_schema import date_from_title
    assert date_from_title("A vs B on 1 January, 1950") == "1950-01-01"
    assert date_from_title("A vs B") is None and date_from_title(None) is None
    assert date_from_title("A vs B on 3 Smarch, 2001") is None


def test_normalize_falls_back_to_longest_string_column():
    rec = normalize_row({"short": "abc", "body_unknown_name": LONG}, row_index=0)
    assert rec["field_map"]["text"] == "body_unknown_name"


def test_normalize_rejects_rows_without_text():
    with pytest.raises(JudgmentSchemaError):
        normalize_row({"Text": "too short"}, row_index=1)


def test_clean_text_keeps_wording():
    assert clean_text("Section  302\u00a0IPC\r\napplies") == "Section 302 IPC\napplies"


# ---- chunking
def test_chunks_overlap_and_keep_offsets():
    text = " ".join(f"w{i}" for i in range(500))
    chunks = chunk_text(text, words_per_chunk=100, overlap=20)
    assert [len(c.text.split()) for c in chunks][:-1] == [100] * (len(chunks) - 1)
    assert chunks[1].text.split()[0] == "w80"            # 20-word overlap
    assert chunks[-1].text.split()[-1] == "w499"          # nothing dropped at the end
    for c in chunks:
        assert text[c.start:c.end] == c.text


def test_chunk_cap_and_bad_settings():
    assert len(chunk_text(LONG, 50, 10, max_chunks=2)) == 2
    assert chunk_text("   ") == []
    with pytest.raises(ValueError):
        chunk_text("a b", words_per_chunk=10, overlap=10)


# ---- index
def _docs():
    return [
        {"case_id": "ik:1", "text": "bail application dowry harassment anticipatory bail granted " * 40},
        {"case_id": "ik:2", "text": "income tax assessment appeal depreciation deduction tribunal " * 40},
        {"case_id": "ik:3", "text": "land acquisition compensation market value award collector " * 40},
    ]


def test_build_and_search_returns_judgments_ranked(tmp_path):
    meta = build_index(_docs(), HashEmbedder(), tmp_path, words_per_chunk=60, overlap=10, batch_chunks=4)
    assert meta["judgments"] == 3 and meta["chunks"] > 3
    index = JudgmentIndex.load(tmp_path)
    hits = index.search("anticipatory bail in a dowry harassment case", HashEmbedder(), k=2)
    assert hits[0].case_id == "ik:1"
    assert len({h.case_id for h in hits}) == len(hits)    # one result per judgment
    assert hits[0].score >= hits[1].score


def test_search_can_exclude_the_query_judgment(tmp_path):
    build_index(_docs(), HashEmbedder(), tmp_path, words_per_chunk=60, overlap=10)
    hits = JudgmentIndex.load(tmp_path).search(_docs()[1]["text"], HashEmbedder(), k=3, exclude={"ik:2"})
    assert "ik:2" not in {h.case_id for h in hits}


def test_search_refuses_a_different_model(tmp_path):
    build_index(_docs(), HashEmbedder(), tmp_path, words_per_chunk=60, overlap=10)
    other = HashEmbedder()
    other.name = "another-model"
    with pytest.raises(ValueError):
        JudgmentIndex.load(tmp_path).search("bail", other)


# ---- store
class FakeResult:
    def __init__(self, n):
        self.upserted_count, self.modified_count = n, 0


class FakeCollection:
    def __init__(self):
        self.batches = []

    def bulk_write(self, ops, ordered=False):
        self.batches.append(list(ops))
        return FakeResult(len(ops))


def test_upsert_batches_by_case_id():
    from backend.services.judgment_store import upsert_judgments
    coll = FakeCollection()
    recs = [{"_id": f"ik:{i}", "case_id": f"ik:{i}", "text": LONG} for i in range(5)]
    stats = upsert_judgments(coll, recs, batch_size=2)
    assert stats == {"seen": 5, "inserted": 5, "updated": 0}
    assert [len(b) for b in coll.batches] == [2, 2, 1]
    op = coll.batches[0][0]
    assert op._filter == {"_id": "ik:0"} and "_id" not in op._doc["$set"]
