"""Thin adapter around OpenNyAI's documented Pipeline and Data API."""
from typing import Any


class OpenNyAIUnavailable(RuntimeError):
    """OpenNyAI dependency or pretrained models are unavailable."""


class OpenNyAIService:
    def __init__(self) -> None:
        self._pipeline: Any | None = None

    def _get_pipeline(self) -> Any:
        if self._pipeline is None:
            try:
                from opennyai import Pipeline
                self._pipeline = Pipeline(
                    components=["NER", "Rhetorical_Role", "Summarizer"],
                    use_gpu=False,
                    verbose=False,
                    ner_model_name="en_legal_ner_sm",
                )
            except Exception as exc:
                raise OpenNyAIUnavailable(
                    "OpenNyAI could not initialize. Install opennyai in Python >=3.13 and allow its pretrained models to download; "
                    f"initialization error: {type(exc).__name__}: {exc}"
                ) from exc
        return self._pipeline

    def analyze(self, text: str) -> dict[str, Any]:
        try:
            from opennyai.utils import Data
            pipeline = self._get_pipeline()
            result = pipeline(Data([text]))[0]
        except OpenNyAIUnavailable:
            raise
        except Exception as exc:
            raise OpenNyAIUnavailable(f"OpenNyAI inference failed: {type(exc).__name__}: {exc}") from exc
        annotations = result.get("annotations", [])
        entities: list[dict[str, Any]] = []
        for annotation in annotations:
            for entity in annotation.get("entities", []) or []:
                if isinstance(entity, dict):
                    entities.append(entity)
                else:
                    entities.append({"value": str(entity)})
        return {
            "annotations": annotations,
            "entities": entities,
            "summary": result.get("summary"),
            "model": "OpenNyAI Pipeline (en_legal_ner_sm, Rhetorical_Role, Summarizer)",
            "limitations": [
                "Predictions can be inaccurate and require legal and research review.",
                "OpenNyAI models target English Indian court judgments; performance on other text varies.",
                "Extractive summaries select source text and are not legal advice.",
            ],
        }
