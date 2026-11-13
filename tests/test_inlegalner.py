import json
from types import SimpleNamespace

import pytest

from backend.services import inlegalner_dataset as dataset
from backend.services import ner_evaluation as evaluation


def _nested_row(record_id="r1", text="The Sample Court.", annotations=None):
    return {
        "id": record_id,
        "data": {"text": text},
        "annotations": annotations if annotations is not None else [{"result": [
            {"value": {"start": 4, "end": 10, "text": "Sample", "labels": ["COURT"]}}
        ]}],
        "meta": {"source": "synthetic fixture"},
    }


def test_annotation_parser_preserves_nested_label_studio_structure():
    row = _nested_row()
    original_annotations = json.loads(json.dumps(row["annotations"]))
    normalized = dataset.parse_record(row)
    assert normalized["entities"] == [{"start": 4, "end": 10, "text": "Sample", "label": "COURT"}]
    assert row["annotations"] == original_annotations
    assert normalized["meta"]["source"] == "synthetic fixture"


def test_annotation_parser_accepts_flat_annotations_and_optional_metadata():
    row = {"id": "flat", "text": "Sample Court", "annotations": [
        {"start": 0, "end": 6, "text": "Sample", "labels": ["COURT", "ORG"]}
    ]}
    normalized = dataset.parse_record(row)
    assert {item["label"] for item in normalized["entities"]} == {"COURT", "ORG"}
    assert normalized["meta"] == {}


def test_annotation_parser_rejects_bad_offsets():
    row = _nested_row(annotations=[{"result": [{"value": {"start": -1, "end": 5, "text": "bad", "labels": ["COURT"]}}]}])
    with pytest.raises(dataset.DatasetSchemaError, match="out-of-range"):
        dataset.parse_record(row)


def test_missing_huggingface_token_is_actionable(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    # Prevent a developer's local .env from repopulating HF_TOKEN during this
    # negative-path test; the test should be independent of local credentials.
    monkeypatch.setattr(dataset, "load_dotenv", lambda: None)
    with pytest.raises(dataset.DatasetUnavailable, match="HF_TOKEN"):
        dataset._token()


def test_huggingface_token_is_used_only_as_auth_header(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "hf_test_only")
    session = dataset._session()
    assert session.headers["Authorization"] == "Bearer hf_test_only"
    assert "hf_test_only" not in session.headers.get("User-Agent", "")


def test_file_download_resumes_and_skips_verified_cached_file(tmp_path):
    target = tmp_path / "train" / "0000.parquet"
    target.parent.mkdir(parents=True)
    target.with_suffix(".parquet.part").write_bytes(b"par")

    class Response:
        status_code = 206
        headers = {"Content-Range": "bytes 3-6/7", "Content-Length": "4"}

        def raise_for_status(self):
            return None

        def iter_content(self, chunk_size):
            assert chunk_size > 0
            yield b"quet"

        def close(self):
            return None

    class Session:
        calls = 0

        def get(self, url, headers, stream, timeout):
            self.calls += 1
            assert url == "https://example.test/train.parquet"
            assert headers == {"Range": "bytes=3-"}
            assert stream is True
            return Response()

    session = Session()
    record = dataset._download_file(session, "https://example.test/train.parquet", target, expected_size=7)
    assert target.read_bytes() == b"parquet"
    assert record["size_bytes"] == 7
    cached = dataset._download_file(session, "https://example.test/train.parquet", target, 7, record)
    assert cached == record
    assert session.calls == 1


def test_downloader_preserves_requested_splits_and_writes_verified_manifest(monkeypatch, tmp_path):
    root = tmp_path / "raw" / "inlegalner"
    manifest_path = root / "manifest.json"
    monkeypatch.setattr(dataset, "DATA_ROOT", root)
    monkeypatch.setattr(dataset, "MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(dataset, "_session", lambda: object())
    monkeypatch.setattr(dataset, "_discover_split_names", lambda _session: {"train", "dev", "test"})
    monkeypatch.setattr(dataset, "_parquet_items", lambda _session, split: [{"url": "u", "filename": "0000.parquet", "expected_size": 7}])

    def download(_session, _url, target, _expected_size, _previous_record=None):
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"parquet")
        return {"filename": target.name, "size_bytes": 7, "sha256": "abc"}

    monkeypatch.setattr(dataset, "_download_file", download)
    monkeypatch.setattr(dataset, "_parquet_row_count", lambda path: {"train": 4, "dev": 2, "test": 3}[path.parent.name])
    result = dataset.download_dataset(["train", "dev", "test"])
    assert [item["name"] for item in result["splits"]] == ["train", "dev", "test"]
    assert [item["record_count"] for item in result["splits"]] == [4, 2, 3]
    assert all((root / name / "0000.parquet").is_file() for name in ("train", "dev", "test"))


def test_strict_metrics_count_exact_span_label_matches():
    acc = evaluation._Accumulator()
    gold = [{"start": 0, "end": 4, "text": "Court", "label": "COURT"}]
    predicted = [{"start": 0, "end": 4, "text": "Court", "label": "ORG"}]
    acc.add("r1", gold, predicted)
    metrics = acc.report()
    assert metrics["strict_span_label_micro"]["true_positive"] == 0
    assert metrics["strict_span_label_micro"]["false_positive"] == 1
    assert metrics["strict_span_label_micro"]["false_negative"] == 1
    assert metrics["same_span_label_mismatch_count"] == 1


def test_evaluation_batches_caches_predictions_and_reuses_report(monkeypatch, tmp_path):
    root = tmp_path / "raw" / "inlegalner"
    manifest = {"dataset_id": dataset.DATASET_ID, "revision": "fixture-revision", "splits": {
        "test": {"record_count": 3, "files": [{"filename": "test.parquet", "sha256": "fixture"}]}
    }}
    monkeypatch.setattr(evaluation, "DATA_ROOT", root)
    monkeypatch.setattr(evaluation, "EVALUATION_ROOT", tmp_path / "processed" / "evaluations")
    monkeypatch.setattr(evaluation, "load_manifest", lambda: manifest)
    rows = [
        _nested_row("r1", "The Sample Court."),
        _nested_row("r2", "Other Court.", annotations=[]),
        _nested_row("r3", "Third Court.", annotations=[]),
    ]
    monkeypatch.setattr(evaluation, "iter_raw_rows", lambda split, batch_size: iter(rows))

    class FakeService:
        def __init__(self):
            self.calls = []

        def analyze_batch(self, texts):
            self.calls.append(list(texts))
            return [{"entities": ([{"start": 4, "end": 10, "text": "Sample", "labels": ["COURT"]}]
                              if text == "The Sample Court." else [])} for text in texts]

    service = FakeService()
    first = evaluation.evaluate_ner(split="test", batch_size=2, service=service)
    assert first["sample_size"] == 3
    assert first["inferred_records_this_run"] == 3
    assert len(service.calls) == 2
    assert first["metrics"]["strict_span_label_micro"]["f1"] == 1.0

    second = evaluation.evaluate_ner(split="test", batch_size=2, service=service)
    assert second["cached"] is True
    assert len(service.calls) == 2


def test_resume_skips_records_already_in_checkpoint(monkeypatch, tmp_path):
    root = tmp_path / "raw" / "inlegalner"
    manifest = {"dataset_id": dataset.DATASET_ID, "revision": "resume-revision", "splits": {
        "test": {"record_count": 2, "files": [{"filename": "test.parquet", "sha256": "fixture"}]}
    }}
    monkeypatch.setattr(evaluation, "DATA_ROOT", root)
    monkeypatch.setattr(evaluation, "EVALUATION_ROOT", tmp_path / "processed" / "evaluations")
    monkeypatch.setattr(evaluation, "load_manifest", lambda: manifest)
    rows = [_nested_row("r1"), _nested_row("r2", annotations=[])]
    monkeypatch.setattr(evaluation, "iter_raw_rows", lambda split, batch_size: iter(rows))
    key = evaluation._cache_key("test", manifest)
    predictions_path, _, _ = evaluation.evaluation_paths("test", key)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.write_text(json.dumps({"id": "r1", "entities": [{
        "start": 4, "end": 10, "text": "Sample", "label": "COURT"
    }]}) + "\n", encoding="utf-8")

    class FakeService:
        def __init__(self):
            self.calls = []

        def analyze_batch(self, texts):
            self.calls.append(list(texts))
            return [{"entities": []} for _ in texts]

    service = FakeService()
    report = evaluation.evaluate_ner(split="test", batch_size=2, service=service)
    assert report["sample_size"] == 2
    assert report["inferred_records_this_run"] == 1
    assert service.calls == [["The Sample Court."]]


def test_partial_final_checkpoint_line_is_discarded_for_resume(tmp_path):
    checkpoint = tmp_path / "predictions.jsonl"
    checkpoint.write_bytes(b'{"id":"r1","entities":[]}\n{"id":"partial"')
    cached = evaluation._load_prediction_checkpoint(checkpoint)
    assert cached == {"r1": []}
    assert checkpoint.read_bytes() == b'{"id":"r1","entities":[]}\n'


def test_dataset_api_status_and_local_examples(monkeypatch):
    import backend.routers.dataset as dataset_routes

    monkeypatch.setattr(dataset_routes, "dataset_status", lambda: {
        "dataset_id": dataset.DATASET_ID, "gated": True, "local_available": False,
        "revision": None, "splits": [
            {"name": name, "available": False, "record_count": None, "file_count": 0, "bytes": 0}
            for name in ("train", "dev", "test")
        ], "total_bytes": 0, "message": "not downloaded"
    })
    response = dataset_routes.get_status()
    assert response["local_available"] is False

    monkeypatch.setattr(dataset_routes, "list_examples", lambda *args, **kwargs: [{
        "id": "r1", "split": "test", "text": "Sample", "annotations": [], "source": None
    }])
    response = dataset_routes.get_examples(split="test", offset=0, limit=1)
    assert response["examples"][0]["id"] == "r1"


def test_api_evaluation_uses_shared_service_and_queues_background_work(monkeypatch):
    import backend.routers.dataset as dataset_routes
    from backend.schemas.dataset import EvaluateNERRequest

    monkeypatch.setattr(dataset_routes, "dataset_status", lambda: {
        "splits": [{"name": "test", "available": True}]
    })

    class Background:
        task = None

        def add_task(self, fn, *args):
            self.task = (fn, args)

    service = object()
    background = Background()
    response = dataset_routes.start_ner_evaluation(
        EvaluateNERRequest(split="test", batch_size=2), background,
        SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(nlp_service=service))),
    )
    assert response["status"] == "queued"
    assert background.task[1][-1] is service
    observed = {}
    monkeypatch.setattr(dataset_routes, "evaluate_ner", lambda **kwargs: observed.update(kwargs))
    background.task[0](*background.task[1])
    assert observed["service"] is service
    assert dataset_routes._active_job is None


def test_prediction_label_mapping_from_list_values():
    predicted = evaluation._prediction_entities({"entities": [{
        "start": 0, "end": 5, "text": "Court", "labels": ["COURT", "ORG"]
    }]})
    assert {item["label"] for item in predicted} == {"COURT", "ORG"}


def test_evaluation_request_batch_size_validation():
    from pydantic import ValidationError
    from backend.schemas.dataset import EvaluateNERRequest

    assert EvaluateNERRequest(split="test", batch_size=4).batch_size == 4
    with pytest.raises(ValidationError):
        EvaluateNERRequest(split="test", batch_size=0)
