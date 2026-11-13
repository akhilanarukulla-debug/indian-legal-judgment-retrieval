"""Local storage and schema helpers for OpenNyAI's gated InLegalNER dataset."""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterator
from urllib.parse import unquote, urlparse

import requests
from dotenv import load_dotenv


DATASET_ID = "opennyaiorg/InLegalNER"
SPLIT_NAMES = ("train", "dev", "test")
DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "inlegalner"
MANIFEST_PATH = DATA_ROOT / "manifest.json"
VIEWER_BASE = "https://datasets-server.huggingface.co"
HUB_BASE = "https://huggingface.co"
REQUEST_TIMEOUT = (15, 90)


class DatasetUnavailable(RuntimeError):
    """The local dataset is missing or gated access has not been configured."""


class DatasetSchemaError(ValueError):
    """A record does not conform to the InLegalNER annotation structure."""


def load_manifest() -> dict[str, Any] | None:
    if not MANIFEST_PATH.exists():
        return None
    try:
        return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetUnavailable(f"Dataset manifest is unreadable: {exc}") from exc


def dataset_status() -> dict[str, Any]:
    manifest = load_manifest()
    split_data = (manifest or {}).get("splits", {})
    splits = []
    for name in SPLIT_NAMES:
        info = split_data.get(name, {})
        files = info.get("files", [])
        splits.append({
            "name": name,
            "available": bool(files) and all((DATA_ROOT / name / f["filename"]).is_file() for f in files),
            "record_count": info.get("record_count"),
            "file_count": len(files),
            "bytes": sum(f.get("size_bytes", 0) for f in files),
        })
    return {
        "dataset_id": DATASET_ID,
        "gated": True,
        "local_available": bool(manifest) and any(s["available"] for s in splits),
        "revision": (manifest or {}).get("revision"),
        "splits": splits,
        "total_bytes": sum(s["bytes"] for s in splits),
        "message": None if manifest else "Dataset is not downloaded. Accept Hugging Face access conditions, set HF_TOKEN in .env, then run scripts/download_inlegalner.py.",
    }


def _token() -> str:
    load_dotenv()
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise DatasetUnavailable(
            "HF_TOKEN is not configured. Accept the InLegalNER access conditions on Hugging Face and set HF_TOKEN in the project .env file."
        )
    return token


def _session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"Authorization": f"Bearer {_token()}", "User-Agent": "indian-legal-judgment-retrieval/0.1"})
    return session


def _get_json(session: requests.Session, url: str) -> dict[str, Any] | list[Any]:
    try:
        response = session.get(url, timeout=REQUEST_TIMEOUT)
        if response.status_code in (401, 403):
            raise DatasetUnavailable(
                "Hugging Face denied dataset access. Log in, accept the InLegalNER sharing conditions, and use a read token with access."
            )
        response.raise_for_status()
        return response.json()
    except DatasetUnavailable:
        raise
    except (requests.RequestException, ValueError) as exc:
        raise DatasetUnavailable(f"Could not query Hugging Face dataset metadata: {exc}") from exc


def _discover_split_names(session: requests.Session) -> set[str]:
    url = f"{VIEWER_BASE}/splits?dataset={DATASET_ID.replace('/', '%2F')}"
    payload = _get_json(session, url)
    rows = payload.get("splits", []) if isinstance(payload, dict) else []
    found = {
        str(row.get("split")) for row in rows
        if isinstance(row, dict) and row.get("config", "default") == "default"
    }
    missing = set(SPLIT_NAMES) - found
    if missing:
        raise DatasetUnavailable(f"Hugging Face did not report expected split(s): {', '.join(sorted(missing))}. Available: {sorted(found)}")
    return found


def _parquet_items(session: requests.Session, split: str) -> list[dict[str, Any]]:
    url = f"{HUB_BASE}/api/datasets/{DATASET_ID}/parquet/default/{split}"
    payload = _get_json(session, url)
    items = payload.get("parquet_files", []) if isinstance(payload, dict) else payload
    if not isinstance(items, list) or not items:
        raise DatasetUnavailable(f"Hugging Face returned no Parquet files for split '{split}'.")
    result: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        if isinstance(item, str):
            file_url, expected_size = item, None
            filename = Path(unquote(urlparse(item).path)).name or f"{split}-{index:05d}.parquet"
        elif isinstance(item, dict) and item.get("url"):
            file_url = item["url"]
            expected_size = item.get("size")
            filename = item.get("filename") or Path(unquote(urlparse(file_url).path)).name or f"{split}-{index:05d}.parquet"
        else:
            raise DatasetUnavailable(f"Unexpected Parquet file entry in Hugging Face response for '{split}'.")
        # Hub API URLs sometimes use generic shard names, so include the split in the local directory.
        result.append({"url": file_url, "filename": filename, "expected_size": expected_size})
    return result


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(
    session: requests.Session,
    url: str,
    target: Path,
    expected_size: int | None,
    previous_record: dict[str, Any] | None = None,
) -> dict[str, Any]:
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_suffix(target.suffix + ".part")
    if target.exists():
        size = target.stat().st_size
        digest = _sha256(target)
        prior_matches = previous_record is None or (
            previous_record.get("size_bytes") == size and previous_record.get("sha256") == digest
        )
        if (expected_size is None or size == expected_size) and prior_matches:
            return {"filename": target.name, "size_bytes": size, "sha256": digest}
        target.unlink()
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    try:
        response = session.get(url, headers=headers, stream=True, timeout=REQUEST_TIMEOUT)
        if response.status_code in (401, 403):
            raise DatasetUnavailable("Hugging Face denied Parquet download; confirm that dataset access was approved.")
        response.raise_for_status()
        append = offset > 0 and response.status_code == 206
        if offset and not append:
            offset = 0
        advertised_size = expected_size
        content_range = response.headers.get("Content-Range", "")
        match = re.search(r"/([0-9]+)$", content_range)
        if advertised_size is None and match:
            advertised_size = int(match.group(1))
        content_length = response.headers.get("Content-Length")
        if advertised_size is None and content_length and content_length.isdigit():
            advertised_size = offset + int(content_length) if append else int(content_length)
        mode = "ab" if append else "wb"
        with part.open(mode) as stream:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    stream.write(chunk)
        response.close()
        size = part.stat().st_size
        if advertised_size is not None and size != advertised_size:
            raise DatasetUnavailable(f"Size check failed for {target.name}: expected {advertised_size} bytes, received {size} bytes.")
        part.replace(target)
        return {"filename": target.name, "size_bytes": size, "sha256": _sha256(target)}
    except DatasetUnavailable:
        raise
    except requests.RequestException as exc:
        raise DatasetUnavailable(f"Download failed for {target.name}; any partial .part file is retained for resume: {exc}") from exc


def _parquet_row_count(path: Path) -> int:
    try:
        import pyarrow.parquet as pq
        return int(pq.ParquetFile(path).metadata.num_rows)
    except Exception as exc:
        raise DatasetUnavailable(f"Could not validate Parquet file {path.name}: {exc}") from exc


def download_dataset(
    splits: list[str] | None = None,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Download approved Parquet splits, retaining resumable files and a verified manifest."""
    requested = splits or list(SPLIT_NAMES)
    invalid = set(requested) - set(SPLIT_NAMES)
    if invalid:
        raise ValueError(f"Unsupported split(s): {', '.join(sorted(invalid))}")
    session = _session()
    _discover_split_names(session)
    previous = load_manifest() or {}
    prior_files = {
        split_name: {file.get("filename"): file for file in info.get("files", [])}
        for split_name, info in previous.get("splits", {}).items()
    }
    manifest: dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "revision": previous.get("revision"),
        "source": "Hugging Face Hub Parquet API",
        "updated_unix": int(time.time()),
        "splits": dict(previous.get("splits", {})),
    }
    for split in requested:
        split_dir = DATA_ROOT / split
        records: list[dict[str, Any]] = []
        count = 0
        for item in _parquet_items(session, split):
            target = split_dir / Path(item["filename"]).name
            prior = prior_files.get(split, {}).get(target.name)
            file_record = _download_file(session, item["url"], target, item["expected_size"], prior)
            rows_in_file = _parquet_row_count(target)
            count += rows_in_file
            records.append(file_record)
            if progress_callback:
                progress_callback({
                    "split": split, "file": target.name, "file_bytes": file_record["size_bytes"],
                    "verified_file_rows": rows_in_file, "verified_split_rows": count,
                })
        manifest["splits"][split] = {"files": records, "record_count": count}
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    tmp_manifest = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp_manifest.replace(MANIFEST_PATH)
    return dataset_status()


def iter_raw_rows(split: str, batch_size: int = 64) -> Iterator[dict[str, Any]]:
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unsupported split: {split}")
    manifest = load_manifest()
    if not manifest or not manifest.get("splits", {}).get(split, {}).get("files"):
        raise DatasetUnavailable(f"Split '{split}' is not downloaded. Run scripts/download_inlegalner.py first.")
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise DatasetUnavailable("Parquet reading requires pyarrow. Install requirements.txt.") from exc
    for file_record in manifest["splits"][split]["files"]:
        path = DATA_ROOT / split / file_record["filename"]
        if not path.is_file():
            raise DatasetUnavailable(f"Dataset file is missing: {path}")
        parquet = pq.ParquetFile(path)
        for record_batch in parquet.iter_batches(batch_size=batch_size):
            yield from record_batch.to_pylist()


def _labels(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, (list, tuple)):
        return [str(label) for label in value if label]
    return []


def parse_record(row: dict[str, Any], fallback_id: str = "") -> dict[str, Any]:
    """Normalize one row for processing while leaving the caller's original row untouched."""
    data = row.get("data") or {}
    text = data.get("text") if isinstance(data, dict) else None
    text = text if isinstance(text, str) else row.get("text")
    if not isinstance(text, str) or not text.strip():
        raise DatasetSchemaError("Record is missing non-empty data.text.")
    record_id = str(row.get("id") or fallback_id)
    raw_annotations = row.get("annotations") or []
    if isinstance(raw_annotations, dict):
        raw_annotations = [raw_annotations]
    if not isinstance(raw_annotations, list):
        raise DatasetSchemaError(f"Record {record_id} has an invalid annotations value.")
    entities: list[dict[str, Any]] = []
    for annotation in raw_annotations:
        if not isinstance(annotation, dict):
            continue
        results = annotation.get("result")
        values = results if isinstance(results, list) else [annotation]
        for item in values:
            if not isinstance(item, dict):
                continue
            value = item.get("value") if isinstance(item.get("value"), dict) else item
            start, end, span_text = value.get("start"), value.get("end"), value.get("text")
            labels = _labels(value.get("labels", value.get("label")))
            if start is None and end is None and not labels:
                continue
            try:
                start, end = int(start), int(end)
            except (TypeError, ValueError) as exc:
                raise DatasetSchemaError(f"Record {record_id} has an annotation with invalid start/end offsets.") from exc
            if start < 0 or end <= start or end > len(text):
                raise DatasetSchemaError(f"Record {record_id} has out-of-range entity span [{start}, {end}).")
            if not labels:
                raise DatasetSchemaError(f"Record {record_id} has an entity annotation without a label.")
            if span_text is None:
                span_text = text[start:end]
            if not isinstance(span_text, str):
                raise DatasetSchemaError(f"Record {record_id} has a non-text entity span.")
            for label in labels:
                entities.append({"start": start, "end": end, "text": span_text, "label": label})
    meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
    return {"id": record_id, "text": text, "entities": entities, "meta": meta}


def list_examples(split: str, offset: int = 0, limit: int = 10) -> list[dict[str, Any]]:
    if offset < 0 or limit < 1 or limit > 100:
        raise ValueError("offset must be non-negative and limit must be between 1 and 100")
    examples: list[dict[str, Any]] = []
    for index, row in enumerate(iter_raw_rows(split, batch_size=min(64, limit))):
        if index < offset:
            continue
        normalized = parse_record(row, fallback_id=f"{split}:{index}")
        examples.append({
            "id": normalized["id"], "split": split, "text": normalized["text"],
            "annotations": row.get("annotations", []), "source": normalized["meta"].get("source"),
        })
        if len(examples) >= limit:
            break
    return examples
