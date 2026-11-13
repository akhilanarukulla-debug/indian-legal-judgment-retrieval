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
                            components=["NER"],
                            use_gpu=False,
                            verbose=False,
                            ner_model_name="en_legal_ner_sm",
                            # OpenNyAI's sentence-by-sentence preprocessing can
                            # produce an empty Doc for short judgments, then
                            # fail while combining it. Process each judgment
                            # segment as a document; sentence boundaries are
                            # added below for OpenNyAI's sentence-level output.
                            ner_do_sentence_level=False,
                        )
                        self._ensure_sentence_boundaries(self._pipeline)
                    except Exception as exc:
                        raise OpenNyAIUnavailable(
                            "OpenNyAI could not initialize. Install opennyai in Python >=3.13 and allow its pretrained models to download; "
                            f"initialization error: {type(exc).__name__}: {exc}"
                        ) from exc
        return self._pipeline

    @staticmethod
    def _ensure_sentence_boundaries(pipeline: Any) -> None:
        """Work around OpenNyAI 0.0.15's NER model lacking sentence starts.

        The bundled legal NER spaCy model has only tok2vec/ner components,
        while OpenNyAI postprocessing unconditionally iterates ``doc.sents``.
        Add spaCy's rule-based sentencizer after NER so model inference is not
        affected, while its output docs have boundaries for postprocessing.
        """
        extractor = getattr(pipeline, "__ner_extractor__", None)
        nlp = getattr(extractor, "nlp", None)
        if nlp is None:
            raise RuntimeError("OpenNyAI NER extractor does not expose its spaCy pipeline.")
        if not nlp.has_pipe("sentencizer"):
            nlp.add_pipe("sentencizer", after="ner")

    def analyze(self, text: str) -> dict[str, Any]:
        return self.analyze_batch([text])[0]

    def analyze_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Run a batch through the one shared OpenNyAI pipeline instance."""
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Each judgment text must be a non-empty string.")
        try:
            from opennyai.utils import Data
            pipeline = self._get_pipeline()
            with self._inference_lock:
                data = Data(
                    texts,
                    preprocessing_nlp_model="en_core_web_trf",
                    use_gpu=False,
                    use_cache=False,
                )
                raw_results = pipeline(data)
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
            "model": "OpenNyAI Pipeline (NER: en_legal_ner_sm)",
            "limitations": [
                "Predictions can be inaccurate and require legal and research review.",
                "OpenNyAI models target English Indian court judgments; performance on other text varies.",
                "Rhetorical-role classification and summarization are not enabled in this NER prototype.",
            ],
        }
