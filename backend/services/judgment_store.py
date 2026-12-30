"""MongoDB store for normalized judgments (one document per judgment, _id = case_id).

Set MONGODB_URI and MONGODB_DB in .env. Defaults point to a local MongoDB server.
"""
from __future__ import annotations

import os
import time
from typing import Any, Iterable, Iterator

from dotenv import load_dotenv

DEFAULT_URI = "mongodb://localhost:27017"
DEFAULT_DB = "legal_retrieval"
COLLECTION = "judgments"


class StoreUnavailable(RuntimeError):
    """MongoDB could not be reached."""


def get_collection(uri: str | None = None, db: str | None = None):
    load_dotenv()
    try:
        from pymongo import MongoClient
        from pymongo.errors import PyMongoError
    except ImportError as exc:
        raise StoreUnavailable("pymongo is not installed. Run pip install -r requirements.txt.") from exc
    uri = uri or os.environ.get("MONGODB_URI", DEFAULT_URI)
    db = db or os.environ.get("MONGODB_DB", DEFAULT_DB)
    try:
        client = MongoClient(uri, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")
    except PyMongoError as exc:
        raise StoreUnavailable(f"Could not connect to MongoDB at {uri}: {exc}") from exc
    collection = client[db][COLLECTION]
    collection.create_index("court")
    collection.create_index("case_type")
    return collection


def upsert_judgments(collection, records: Iterable[dict[str, Any]], batch_size: int = 200) -> dict[str, int]:
    """Insert or replace judgments by _id. Fields added later (entities, citations) are kept."""
    from pymongo import UpdateOne
    stats = {"seen": 0, "inserted": 0, "updated": 0}
    ops: list = []

    def flush() -> None:
        if not ops:
            return
        result = collection.bulk_write(ops, ordered=False)
        stats["inserted"] += result.upserted_count
        stats["updated"] += result.modified_count
        ops.clear()

    for record in records:
        stats["seen"] += 1
        doc = {k: v for k, v in record.items() if k != "_id"}
        doc["ingested_unix"] = int(time.time())
        ops.append(UpdateOne({"_id": record["_id"]}, {"$set": doc}, upsert=True))
        if len(ops) >= batch_size:
            flush()
    flush()
    return stats


def iter_judgments(collection, limit: int | None = None, fields: tuple[str, ...] = ("case_id", "text")) -> Iterator[dict[str, Any]]:
    """Judgments in a stable order (by _id), so a --limit run always picks the same subset."""
    cursor = collection.find({}, {f: 1 for f in fields}).sort("_id", 1)
    if limit:
        cursor = cursor.limit(limit)
    yield from cursor


def get_judgments(collection, case_ids: list[str], fields: tuple[str, ...] = ("case_id", "title", "court", "case_type", "date", "source_url")) -> dict[str, dict[str, Any]]:
    docs = collection.find({"_id": {"$in": case_ids}}, {f: 1 for f in fields})
    return {d["_id"]: d for d in docs}
