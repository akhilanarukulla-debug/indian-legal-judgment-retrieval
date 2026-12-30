"""Download and read OpenNyAI's gated InJudgements dataset (about 12k Indian judgments).

Access is gated: log in to Hugging Face, accept the dataset's conditions, and put a
read token in .env as HF_TOKEN. Files go to data/raw/injudgements/, which Git ignores.
The resumable download and Parquet checks reuse the helpers from inlegalner_dataset.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import quote, unquote, urlparse

import requests
from dotenv import load_dotenv

from backend.services.inlegalner_dataset import _download_file, _parquet_row_count

DATASET_ID = "opennyaiorg/InJudgements_dataset"
DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "injudgements"
MANIFEST_PATH = DATA_ROOT / "manifest.json"
VIEWER_BASE = "https://datasets-server.huggingface.co"
HUB_BASE = "https://huggingface.co"
REQUEST_TIMEOUT = (15, 90)


class InJudgementsUnavailable(RuntimeError):
    """The dataset is not downloaded, or Hugging Face access is not set up."""


def _session() -> requests.Session:
    load_dotenv()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise InJudgementsUnavailable(
            "HF_TOKEN is not set. Accept the InJudgements_dataset conditions on Hugging Face "
            "and add a read token to .env as HF_TOKEN."
        )
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {token}", "User-Agent": "indian-legal-judgment-retrieval/0.1"})
    return session


def _get_json(session: requests.Session, url: str) -> Any:
    try:
        response = session.get(url, timeout=REQUEST_TIMEOUT)
        if response.status_code in (401, 403):
            raise InJudgementsUnavailable(
                "Hugging Face denied access. Open the InJudgements_dataset page while logged in, "
                "accept the conditions, and use a token from that account."
            )
        response.raise_for_status()
        return response.json()
    except InJudgementsUnavailable:
        raise
    except (requests.RequestException, ValueError) as exc:
        raise InJudgementsUnavailable(f"Could not read Hugging Face metadata: {exc}") from exc


def discover_splits(session: requests.Session) -> list[tuple[str, str]]:
    """Return (config, split) pairs as Hugging Face reports them."""
    payload = _get_json(session, f"{VIEWER_BASE}/splits?dataset={quote(DATASET_ID, safe='')}")
    rows = payload.get("splits", []) if isinstance(payload, dict) else []
    pairs = [(str(r.get("config", "default")), str(r.get("split"))) for r in rows if isinstance(r, dict) and r.get("split")]
    if not pairs:
        raise InJudgementsUnavailable("Hugging Face reported no splits for InJudgements_dataset.")
    return pairs


def _parquet_items(session: requests.Session, config: str, split: str) -> list[dict[str, Any]]:
    payload = _get_json(session, f"{HUB_BASE}/api/datasets/{DATASET_ID}/parquet/{quote(config)}/{quote(split)}")
    items = payload.get("parquet_files", []) if isinstance(payload, dict) else payload
    if not isinstance(items, list) or not items:
        raise InJudgementsUnavailable(f"No Parquet files listed for {config}/{split}.")
    out = []
    for i, item in enumerate(items):
        url = item if isinstance(item, str) else item.get("url") if isinstance(item, dict) else None
        if not url:
            raise InJudgementsUnavailable(f"Unexpected Parquet entry for {config}/{split}.")
        size = item.get("size") if isinstance(item, dict) else None
        name = (item.get("filename") if isinstance(item, dict) else None) or Path(unquote(urlparse(url).path)).name
        out.append({"url": url, "filename": name or f"{split}-{i:05d}.parquet", "expected_size": size})
    return out


def load_manifest() -> dict[str, Any] | None:
    if not MANIFEST_PATH.exists():
        return None
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def download(progress: Callable[[str], None] | None = None) -> dict[str, Any]:
    """Download every split, resuming partial files, and write a manifest with row counts."""
    session = _session()
    previous = load_manifest() or {}
    prior = {f"{p['config']}/{p['split']}/{f['filename']}": f
             for p in previous.get("parts", []) for f in p.get("files", [])}
    parts = []
    for config, split in discover_splits(session):
        files, rows = [], 0
        for item in _parquet_items(session, config, split):
            target = DATA_ROOT / config / split / Path(item["filename"]).name
            record = _download_file(session, item["url"], target, item["expected_size"],
                                    prior.get(f"{config}/{split}/{target.name}"))
            count = _parquet_row_count(target)
            rows += count
            files.append({**record, "rows": count})
            if progress:
                progress(f"{config}/{split}/{target.name}: {count} rows, {record['size_bytes']} bytes")
        parts.append({"config": config, "split": split, "files": files, "rows": rows})
    manifest = {"dataset_id": DATASET_ID, "updated_unix": int(time.time()), "parts": parts,
                "total_rows": sum(p["rows"] for p in parts)}
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(MANIFEST_PATH)
    return manifest


def iter_rows(batch_size: int = 64) -> Iterator[tuple[str, int, dict[str, Any]]]:
    """Yield (source_file, row_index, row) for every downloaded row."""
    manifest = load_manifest()
    if not manifest or not manifest.get("parts"):
        raise InJudgementsUnavailable("InJudgements is not downloaded. Run scripts/download_injudgements.py first.")
    import pyarrow.parquet as pq
    for part in manifest["parts"]:
        for f in part["files"]:
            path = DATA_ROOT / part["config"] / part["split"] / f["filename"]
            if not path.is_file():
                raise InJudgementsUnavailable(f"Missing file {path}. Run the download again.")
            index = 0
            for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
                for row in batch.to_pylist():
                    yield f"{part['config']}/{part['split']}/{f['filename']}", index, row
                    index += 1


def column_summary() -> dict[str, Any]:
    """Column names and types of each downloaded file, for checking the schema."""
    manifest = load_manifest()
    if not manifest:
        raise InJudgementsUnavailable("InJudgements is not downloaded.")
    import pyarrow.parquet as pq
    out = {}
    for part in manifest["parts"]:
        for f in part["files"]:
            path = DATA_ROOT / part["config"] / part["split"] / f["filename"]
            schema = pq.ParquetFile(path).schema_arrow
            out[f"{part['config']}/{part['split']}/{f['filename']}"] = {n: str(schema.field(n).type) for n in schema.names}
    return out
