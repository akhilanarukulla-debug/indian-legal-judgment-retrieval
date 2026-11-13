from fastapi.testclient import TestClient
import pytest

from backend.main import app, nlp_service
from backend.services.extraction import ExtractionError, extract_pdf_text


client = TestClient(app)


def test_rejects_blank_text():
    response = client.post("/api/judgments/analyze", json={"text": "   "})
    assert response.status_code == 422


def test_rejects_wrong_content_type():
    response = client.post("/api/judgments/analyze", content="hi", headers={"content-type": "text/plain"})
    assert response.status_code == 415


def test_rejects_non_pdf_upload():
    response = client.post("/api/judgments/analyze", files={"file": ("notes.txt", b"hello")})
    assert response.status_code == 415


def test_valid_text_request_returns_structured_response(monkeypatch):
    monkeypatch.setattr(nlp_service, "analyze", lambda text: {
        "annotations": [{"text": text, "labels": "FACTS", "entities": []}],
        "entities": [], "summary": text, "model": "test-double", "limitations": [],
    })
    response = client.post("/api/judgments/analyze", json={"title": "Example", "text": "A judgment."})
    assert response.status_code == 200
    assert response.json()["original_text"] == "A judgment."
    assert response.json()["summary"] == "A judgment."


def test_empty_pdf_bytes_rejected():
    with pytest.raises(ExtractionError, match="valid PDF"):
        extract_pdf_text(b"not a PDF")


def test_pdf_text_extraction(monkeypatch):
    import sys
    import types

    class FakePage:
        def extract_text(self):
            return "Synthetic judgment text."

    class FakeReader:
        def __init__(self, _stream):
            self.pages = [FakePage()]

    fake_pypdf = types.ModuleType("pypdf")
    fake_pypdf.PdfReader = FakeReader
    monkeypatch.setitem(sys.modules, "pypdf", fake_pypdf)
    assert extract_pdf_text(b"%PDF-1.7 fake bytes") == "Synthetic judgment text."


def test_pipeline_adapter_contract(monkeypatch):
    import sys
    import types
    class FakeData:
        def __init__(self, values):
            self.values = values

    class FakePipeline:
        def __call__(self, data):
            assert data.values == ["A sample judgment."]
            return [{"annotations": [{"text": "A sample judgment.", "labels": "FACTS", "entities": [{"value": "Sample"}]}], "summary": "A sample judgment."}]

    from backend.services.opennyai_service import OpenNyAIService
    service = OpenNyAIService()
    service._pipeline = FakePipeline()
    fake_package = types.ModuleType("opennyai")
    fake_utils = types.ModuleType("opennyai.utils")
    fake_utils.Data = FakeData
    monkeypatch.setitem(sys.modules, "opennyai", fake_package)
    monkeypatch.setitem(sys.modules, "opennyai.utils", fake_utils)
    output = OpenNyAIService.analyze(service, "A sample judgment.")
    assert output["summary"] == "A sample judgment."
    assert output["entities"] == [{"value": "Sample"}]


def test_pipeline_adapter_runs_one_reused_batch(monkeypatch):
    import sys
    import types
    from backend.services.opennyai_service import OpenNyAIService

    class FakeData:
        def __init__(self, values):
            self.values = values

    fake_package = types.ModuleType("opennyai")
    fake_utils = types.ModuleType("opennyai.utils")
    fake_utils.Data = FakeData
    monkeypatch.setitem(sys.modules, "opennyai", fake_package)
    monkeypatch.setitem(sys.modules, "opennyai.utils", fake_utils)

    class FakePipeline:
        def __init__(self):
            self.calls = 0

        def __call__(self, data):
            self.calls += 1
            return [{"annotations": [], "summary": None, "entities": []} for _ in data.values]

    service = OpenNyAIService()
    fake_pipeline = FakePipeline()
    service._pipeline = fake_pipeline
    results = service.analyze_batch(["First judgment.", "Second judgment."])
    assert len(results) == 2
    assert fake_pipeline.calls == 1
