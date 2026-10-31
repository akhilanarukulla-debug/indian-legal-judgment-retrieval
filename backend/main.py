"""FastAPI application for Indian judgment analysis."""
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from backend.schemas.judgment import AnalysisResponse, JudgmentInput
from backend.services.extraction import ExtractionError, extract_pdf_text
from backend.services.opennyai_service import OpenNyAIService, OpenNyAIUnavailable

app = FastAPI(title="Indian Judgment Research API", version="0.1.0")
nlp_service = OpenNyAIService()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "nlp": "lazy-loaded"}


@app.post("/api/judgments/analyze", response_model=AnalysisResponse)
async def analyze_judgment(request: Request) -> AnalysisResponse:
    """Analyze plain text JSON or an uploaded text-based PDF (multipart/form-data)."""
    content_type = request.headers.get("content-type", "")
    try:
        if "application/json" in content_type:
            payload = JudgmentInput.model_validate(await request.json())
            text, source = payload.text.strip(), "text"
            title = payload.title
        elif "multipart/form-data" in content_type:
            form = await request.form()
            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                raise HTTPException(status_code=422, detail="Multipart request must include a file field.")
            filename = getattr(upload, "filename", "") or ""
            if not filename.lower().endswith(".pdf"):
                raise HTTPException(status_code=415, detail="Only PDF uploads are supported.")
            raw = await upload.read()
            if len(raw) > 20 * 1024 * 1024:
                raise HTTPException(status_code=413, detail="PDF exceeds the 20 MiB limit.")
            text = extract_pdf_text(raw)
            source, title = "pdf", filename
        else:
            raise HTTPException(status_code=415, detail="Use application/json or multipart/form-data.")
        if not text.strip():
            raise HTTPException(status_code=422, detail="Judgment text is empty.")
        if len(text) > 1_000_000:
            raise HTTPException(status_code=413, detail="Judgment text exceeds the 1,000,000 character limit.")
        result = nlp_service.analyze(text)
        return AnalysisResponse(title=title, source=source, original_text=text, **result)
    except HTTPException:
        raise
    except ExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OpenNyAIUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
