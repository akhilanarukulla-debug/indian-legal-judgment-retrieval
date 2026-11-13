"""Resumable strict span-and-label evaluation for InLegalNER."""
from __future__ import annotations

import hashlib
import json
import os
from importlib.metadata import PackageNotFoundError, version
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from backend.services.inlegalner_dataset import DATA_ROOT, SPLIT_NAMES, DatasetUnavailable, iter_raw_rows, load_manifest, parse_record
from backend.services.opennyai_service import OpenNyAIService


EVALUATION_ROOT = DATA_ROOT.parent.parent / "processed" / "inlegalner" / "evaluations"
MAX_REPORTED_ERRORS = 100
def _package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


MODEL_KEY = (
    f"opennyai=={_package_version('opennyai')}|"
    f"en_legal_ner_sm=={_package_version('en-legal-ner-sm')}|"
    f"spacy=={_package_version('spacy')}|components=NER|whole-doc|sentencizer-after-ner|cpu"
)


class EvaluationError(RuntimeError):
    """Evaluation could not be started or completed."""


def _cache_key(split: str, manifest: dict[str, Any]) -> str:
    identity = {
        "dataset": manifest.get("dataset_id"),
        "revision": manifest.get("revision"),
        "files": [(item.get("filename"), item.get("sha256"))
                  for item in manifest.get("splits", {}).get(split, {}).get("files", [])]
                 if not manifest.get("revision") else [],
        "split": split,
        "model": MODEL_KEY,
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _prediction_entities(result: dict[str, Any]) -> list[dict[str, Any]]:
    entities = result.get("entities", []) or []
    normalized: list[dict[str, Any]] = []
    for entity in entities:
        if not isinstance(entity, dict):
            continue
        try:
            start, end = int(entity["start"]), int(entity["end"])
        except (KeyError, TypeError, ValueError):
            continue
        raw_labels = entity.get("labels", entity.get("label", []))
        labels = [raw_labels] if isinstance(raw_labels, str) else list(raw_labels or [])
        for label in labels:
            if label:
                normalized.append({"start": start, "end": end, "text": entity.get("text", ""), "label": str(label)})
    return normalized


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"true_positive": tp, "false_positive": fp, "false_negative": fn,
            "precision": precision, "recall": recall, "f1": f1}


class _Accumulator:
    def __init__(self) -> None:
        self.tp = self.fp = self.fn = 0
        self.by_label: dict[str, Counter[str]] = {}
        self.same_span_label_mismatches = 0
        self.incorrect_predictions: list[dict[str, Any]] = []
        self.missed_entities: list[dict[str, Any]] = []
        self.label_mismatches: list[dict[str, Any]] = []

    def add(self, record_id: str, gold: list[dict[str, Any]], predicted: list[dict[str, Any]]) -> None:
        gold_by_key = {(e["start"], e["end"], e["label"]): e for e in gold}
        pred_by_key = {(e["start"], e["end"], e["label"]): e for e in predicted}
        gold_keys, pred_keys = set(gold_by_key), set(pred_by_key)
        correct = gold_keys & pred_keys
        extras = pred_keys - gold_keys
        misses = gold_keys - pred_keys
        self.tp += len(correct)
        self.fp += len(extras)
        self.fn += len(misses)
        labels = {key[2] for key in gold_keys | pred_keys}
        for label in labels:
            counts = self.by_label.setdefault(label, Counter())
            counts["tp"] += sum(key in correct and key[2] == label for key in correct)
            counts["fp"] += sum(key[2] == label for key in extras)
            counts["fn"] += sum(key[2] == label for key in misses)
        gold_spans: dict[tuple[int, int], set[str]] = {}
        pred_spans: dict[tuple[int, int], set[str]] = {}
        for start, end, label in gold_keys:
            gold_spans.setdefault((start, end), set()).add(label)
        for start, end, label in pred_keys:
            pred_spans.setdefault((start, end), set()).add(label)
        for span in gold_spans.keys() & pred_spans.keys():
            if gold_spans[span] != pred_spans[span]:
                self.same_span_label_mismatches += 1
                if len(self.label_mismatches) < MAX_REPORTED_ERRORS:
                    self.label_mismatches.append({"record_id": record_id, "start": span[0], "end": span[1],
                                                  "expected_labels": sorted(gold_spans[span]),
                                                  "predicted_labels": sorted(pred_spans[span])})
        if extras and len(self.incorrect_predictions) < MAX_REPORTED_ERRORS:
            self.incorrect_predictions.append({"record_id": record_id,
                                               "predicted": [pred_by_key[key] for key in sorted(extras)]})
        if misses and len(self.missed_entities) < MAX_REPORTED_ERRORS:
            self.missed_entities.append({"record_id": record_id,
                                         "expected": [gold_by_key[key] for key in sorted(misses)]})

    def report(self) -> dict[str, Any]:
        micro = _prf(self.tp, self.fp, self.fn)
        labels = {label: _prf(counts["tp"], counts["fp"], counts["fn"])
                  for label, counts in sorted(self.by_label.items())}
        macro_f1 = sum(item["f1"] for item in labels.values()) / len(labels) if labels else 0.0
        return {
            "strict_span_label_micro": micro,
            "macro_f1_over_labels_with_support": macro_f1,
            "per_label": labels,
            "same_span_label_mismatch_count": self.same_span_label_mismatches,
            "incorrect_prediction_records": self.incorrect_predictions,
            "missed_entity_records": self.missed_entities,
            "label_mismatch_records": self.label_mismatches,
            "error_examples_truncated_at": MAX_REPORTED_ERRORS,
        }


def evaluation_paths(split: str, key: str) -> tuple[Path, Path, Path]:
    directory = EVALUATION_ROOT / split
    return directory / f"{key}.predictions.jsonl", directory / f"{key}.report.json", directory / f"{key}.status.json"


def _load_prediction_checkpoint(path: Path) -> dict[str, list[dict[str, Any]]]:
    cached: dict[str, list[dict[str, Any]]] = {}
    if not path.exists():
        return cached
    valid_bytes = 0
    with path.open("rb") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                break
            try:
                row = json.loads(line)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise EvaluationError(f"Invalid completed line in prediction checkpoint {path.name}: {exc}") from exc
            cached[str(row["id"])] = row.get("entities", [])
            valid_bytes += len(line)
    # A killed process can leave a partial final line. Truncate only that
    # incomplete tail so the next run can append valid JSONL and infer its ID.
    if path.stat().st_size != valid_bytes:
        with path.open("r+b") as stream:
            stream.truncate(valid_bytes)
    return cached


def get_evaluation_status(split: str) -> dict[str, Any]:
    if split not in SPLIT_NAMES:
        raise ValueError(f"Unsupported split: {split}")
    manifest = load_manifest()
    if not manifest or not manifest.get("splits", {}).get(split):
        return {"split": split, "status": "not_available", "message": "Download the dataset split first."}
    key = _cache_key(split, manifest)
    _, report_path, status_path = evaluation_paths(split, key)
    report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else None
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {
        "split": split, "status": "not_run", "cache_key": key,
    }
    if report is not None:
        status["report"] = report
    return status


def evaluate_ner(
    split: str = "test",
    batch_size: int = 4,
    force: bool = False,
    progress_callback: Callable[[dict[str, Any]], None] | None = None,
    service: OpenNyAIService | None = None,
) -> dict[str, Any]:
    if split not in SPLIT_NAMES:
        raise ValueError(f"split must be one of {', '.join(SPLIT_NAMES)}")
    if not 1 <= batch_size <= 32:
        raise ValueError("batch_size must be between 1 and 32")
    manifest = load_manifest()
    if not manifest or not manifest.get("splits", {}).get(split, {}).get("files"):
        raise DatasetUnavailable(f"Split '{split}' is not downloaded.")
    key = _cache_key(split, manifest)
    predictions_path, report_path, status_path = evaluation_paths(split, key)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    if report_path.exists() and not force:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        report["cached"] = True
        return report
    if force:
        predictions_path.unlink(missing_ok=True)
        report_path.unlink(missing_ok=True)

    cached = _load_prediction_checkpoint(predictions_path)
    model = service or OpenNyAIService()
    accumulator = _Accumulator()
    processed = 0
    inferred = 0
    total = manifest["splits"][split].get("record_count")
    status = {"split": split, "status": "running", "cache_key": key, "dataset_revision": manifest.get("revision"),
              "model": MODEL_KEY, "processed_records": 0, "total_records": total, "inferred_records": 0,
              "batch_size": batch_size, "updated_at": datetime.now(timezone.utc).isoformat()}

    def publish() -> None:
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status["processed_records"] = processed
        status["inferred_records"] = inferred
        status["updated_at"] = datetime.now(timezone.utc).isoformat()
        temporary = status_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(status, indent=2), encoding="utf-8")
        temporary.replace(status_path)
        if progress_callback:
            progress_callback(dict(status))

    batch: list[dict[str, Any]] = []
    try:
        publish()
        with predictions_path.open("a", encoding="utf-8") as checkpoint:
            def evaluate_pending(pending: list[dict[str, Any]]) -> None:
                nonlocal processed, inferred
                results = model.analyze_batch([item["text"] for item in pending])
                for item, result in zip(pending, results, strict=True):
                    predicted = _prediction_entities(result)
                    checkpoint.write(json.dumps({"id": item["id"], "entities": predicted}, ensure_ascii=False) + "\n")
                    accumulator.add(item["id"], item["entities"], predicted)
                    processed += 1
                    inferred += 1
                checkpoint.flush()
                os.fsync(checkpoint.fileno())

            for index, raw in enumerate(iter_raw_rows(split, batch_size=max(batch_size, 16))):
                item = parse_record(raw, fallback_id=f"{split}:{index}")
                if item["id"] in cached:
                    accumulator.add(item["id"], item["entities"], cached[item["id"]])
                    processed += 1
                    continue
                batch.append(item)
                if len(batch) >= batch_size:
                    evaluate_pending(batch)
                    batch.clear()
                    publish()
            if batch:
                evaluate_pending(batch)
                batch.clear()
                publish()
        report = {
            "dataset_id": manifest.get("dataset_id"), "dataset_revision": manifest.get("revision"),
            "split": split, "sample_size": processed, "model": MODEL_KEY, "cache_key": key,
            "metrics": accumulator.report(), "inferred_records_this_run": inferred,
            "created_at": datetime.now(timezone.utc).isoformat(), "cached": False,
        }
        tmp_report = report_path.with_suffix(".json.tmp")
        tmp_report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_report.replace(report_path)
        status.update({"status": "completed", "processed_records": processed, "inferred_records": inferred,
                       "report_path": report_path.name, "updated_at": datetime.now(timezone.utc).isoformat()})
        publish()
        return report
    except Exception as exc:
        status.update({"status": "failed", "error": f"{type(exc).__name__}: {exc}"})
        publish()
        raise
