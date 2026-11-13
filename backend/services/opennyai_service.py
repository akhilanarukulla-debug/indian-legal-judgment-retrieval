"""Thin adapter around OpenNyAI's documented Pipeline and Data API."""
from typing import Any
from threading import Lock


class OpenNyAIUnavailable(RuntimeError):
    """OpenNyAI dependency or pretrained models are unavailable."""


class OpenNyAIService:
    def __init__(self) -> None:
        self._pipeline: Any | None = None
        self._pipeline_lock = Lock()
        self._inference_lock = Lock()

    def _get_pipeline(self) -> Any:
        if self._pipeline is None:
            with self._pipeline_lock:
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
        return self.analyze_batch([text])[0]

    def analyze_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Run a batch through the one shared OpenNyAI pipeline instance."""
        if not texts:
            return []
        try:
            from opennyai.utils import Data
            pipeline = self._get_pipeline()
            with self._inference_lock:
                raw_results = pipeline(Data(texts))
        except OpenNyAIUnavailable:
            raise
        except Exception as exc:
            raise OpenNyAIUnavailable(f"OpenNyAI inference failed: {type(exc).__name__}: {exc}") from exc
        if isinstance(raw_results, dict):
            raw_results = [raw_results]
        if len(raw_results) != len(texts):
            raise OpenNyAIUnavailable(
                f"OpenNyAI returned {len(raw_results)} result(s) for a batch of {len(texts)} text(s)."
            )
        return [self._format_result(result) for result in raw_results]

    @staticmethod
    def _format_result(result: dict[str, Any]) -> dict[str, Any]:
        annotations = result.get("annotations", [])
        entities: list[dict[str, Any]] = []
        for annotation in annotations:
            for entity in annotation.get("entities", []) or []:
                entities.append(entity if isinstance(entity, dict) else {"value": str(entity)})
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
