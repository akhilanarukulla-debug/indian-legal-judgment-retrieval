"""Local InLegalNER dataset and evaluation API."""
from threading import Lock

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request, status

from backend.schemas.dataset import (
    DatasetExamplesResponse,
    DatasetSplitStatus,
    DatasetStatusResponse,
    EvaluateNERRequest,
    EvaluationJobResponse,
    EvaluationStatusResponse,
)
from backend.services.inlegalner_dataset import DatasetUnavailable, dataset_status, list_examples
from backend.services.ner_evaluation import evaluate_ner, get_evaluation_status
from backend.services.opennyai_service import OpenNyAIService

router = APIRouter(prefix="/api/dataset", tags=["dataset"])
_job_lock = Lock()
_active_job: str | None = None


@router.get("/status", response_model=DatasetStatusResponse)
def get_status() -> dict:
    return dataset_status()


@router.get("/splits", response_model=list[DatasetSplitStatus])
def get_splits() -> list[dict]:
    return dataset_status()["splits"]


@router.get("/examples", response_model=DatasetExamplesResponse)
def get_examples(
    split: str = Query(default="test", pattern="^(train|dev|test)$"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=10, ge=1, le=100),
) -> dict:
    try:
        examples = list_examples(split, offset=offset, limit=limit)
        return {"split": split, "offset": offset, "limit": limit, "examples": examples}
    except DatasetUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _run_evaluation(split: str, batch_size: int, force: bool, service: OpenNyAIService) -> None:
    global _active_job
    try:
        evaluate_ner(split=split, batch_size=batch_size, force=force, service=service)
    except Exception:
        # The evaluation service records its failed status and error message.
        pass
    finally:
        with _job_lock:
            _active_job = None


@router.post("/evaluate-ner", response_model=EvaluationJobResponse, status_code=status.HTTP_202_ACCEPTED)
def start_ner_evaluation(request: EvaluateNERRequest, background_tasks: BackgroundTasks, http_request: Request) -> dict:
    global _active_job
    state = dataset_status()
    selected = next(item for item in state["splits"] if item["name"] == request.split)
    if not selected["available"]:
        raise HTTPException(status_code=409, detail=f"Split '{request.split}' is not downloaded. Run scripts/download_inlegalner.py first.")
    with _job_lock:
        if _active_job is not None:
            raise HTTPException(status_code=409, detail=f"NER evaluation is already running for split '{_active_job}'.")
        _active_job = request.split
    background_tasks.add_task(
        _run_evaluation, request.split, request.batch_size, request.force, http_request.app.state.nlp_service
    )
    return {"split": request.split, "status": "queued", "message": "Evaluation started in the background. Poll GET /api/dataset/evaluation for progress and results."}


@router.get("/evaluation", response_model=EvaluationStatusResponse)
def get_evaluation(split: str = Query(default="test", pattern="^(train|dev|test)$")) -> dict:
    try:
        return get_evaluation_status(split)
    except (DatasetUnavailable, ValueError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
