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


def test_analyze_openapi_documents_json_and_pdf_request_bodies():
    request_body = app.openapi()["paths"]["/api/judgments/analyze"]["post"]["requestBody"]
    assert request_body["required"] is True
    assert set(request_body["content"]) == {"application/json", "multipart/form-data"}
    assert "text" in request_body["content"]["application/json"]["schema"]["properties"]
    assert request_body["content"]["multipart/form-data"]["schema"]["properties"]["file"]["format"] == "binary"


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
        def __init__(self, values, **kwargs):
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
        def __init__(self, values, **kwargs):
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


def test_pipeline_initialization_adds_sentencizer_after_ner(monkeypatch):
    import sys
    import types
    from backend.services.opennyai_service import OpenNyAIService

    class FakeNLP:
        def __init__(self):
            self.pipe_names = ["tok2vec", "ner"]
            self.added = None

        def has_pipe(self, name):
            return name in self.pipe_names

        def add_pipe(self, name, after):
            self.added = (name, after)
            self.pipe_names.append(name)

    class FakePipeline:
        def __init__(self, **kwargs):
            assert kwargs["components"] == ["NER"]
            assert kwargs["ner_do_sentence_level"] is False
            self.__ner_extractor__ = types.SimpleNamespace(nlp=FakeNLP())

    fake_package = types.ModuleType("opennyai")
    fake_package.Pipeline = FakePipeline
    monkeypatch.setitem(sys.modules, "opennyai", fake_package)
    service = OpenNyAIService()
    pipeline = service._get_pipeline()
    assert pipeline.__ner_extractor__.nlp.added == ("sentencizer", "ner")


def test_batch_keeps_sentence_annotations_and_maps_entities(monkeypatch):
    import sys
    import types
    from backend.services.opennyai_service import OpenNyAIService

    class FakeData:
        def __init__(self, values, **kwargs):
            self.values = values

    class FakePipeline:
        def __call__(self, data):
            return [{"annotations": [
                {"text": text, "labels": "FACTS", "entities": [
                    {"text": "Supreme Court", "labels": ["COURT"], "start": 0, "end": 13}
                ]}
            ], "summary": None} for text in data.values]

    fake_package = types.ModuleType("opennyai")
    fake_utils = types.ModuleType("opennyai.utils")
    fake_utils.Data = FakeData
    monkeypatch.setitem(sys.modules, "opennyai", fake_package)
    monkeypatch.setitem(sys.modules, "opennyai.utils", fake_utils)
    service = OpenNyAIService()
    service._pipeline = FakePipeline()
    results = service.analyze_batch(["Supreme Court considered this.", "Supreme Court dismissed it."])
    assert [item["annotations"][0]["labels"] for item in results] == ["FACTS", "FACTS"]
    assert results[0]["entities"][0]["labels"] == ["COURT"]


def test_service_rejects_empty_or_non_text_batch_items():
    from backend.services.opennyai_service import OpenNyAIService

    service = OpenNyAIService()
    assert service.analyze_batch([]) == []
    with pytest.raises(ValueError, match="non-empty string"):
        service.analyze("")
    with pytest.raises(ValueError, match="non-empty string"):
        service.analyze_batch(["Valid judgment.", " "])


def test_inference_exception_is_reported_with_cause(monkeypatch):
    import sys
    import types
    from backend.services.opennyai_service import OpenNyAIService, OpenNyAIUnavailable

    class FakeData:
        def __init__(self, values, **kwargs):
            self.values = values

    class BrokenPipeline:
        def __call__(self, _data):
            raise ValueError("inference fixture failure")

    fake_package = types.ModuleType("opennyai")
    fake_utils = types.ModuleType("opennyai.utils")
    fake_utils.Data = FakeData
    monkeypatch.setitem(sys.modules, "opennyai", fake_package)
    monkeypatch.setitem(sys.modules, "opennyai.utils", fake_utils)
    service = OpenNyAIService()
    service._pipeline = BrokenPipeline()
    with pytest.raises(OpenNyAIUnavailable, match="inference fixture failure") as caught:
        service.analyze("Valid judgment.")
    assert isinstance(caught.value.__cause__, ValueError)
