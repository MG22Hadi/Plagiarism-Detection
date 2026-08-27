from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from pdf_extractor import (
    CorruptedPDFError,
    InvalidPDFError,
    NoExtractableTextError,
    PDFExtractionError,
    extract_pdf_text,
)

from model_service import (
    ModelLoadError,
    analyze_documents,
    analyze_documents_fusion,
    build_passages,
    health_status,
)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={"success": False, "error": str(exc.detail)},
    )


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"success": False, "error": str(exc)},
    )


class CompareRequest(BaseModel):
    suspicious_text: str
    source_text: str
    threshold: float = 80


def count_matches(results):
    return sum(item.get("prediction") == 1 for item in results)


def calculate_plagiarism_percentage(passages, text_length):
    if text_length <= 0:
        return 0

    covered_chars = sum(
        max(0, passage["end_char"] - passage["start_char"])
        for passage in passages
    )
    return round(min(text_length, covered_chars) / text_length * 100)


def validate_request(request: CompareRequest):
    errors = []
    if not request.suspicious_text or not request.suspicious_text.strip():
        errors.append("suspicious_text must not be empty")
    if not request.source_text or not request.source_text.strip():
        errors.append("source_text must not be empty")
    if not 0 <= request.threshold <= 100:
        errors.append("threshold must be between 0 and 100")
    if errors:
        raise HTTPException(status_code=400, detail="; ".join(errors))


def validate_pdf_upload(upload: UploadFile, field_name: str):
    if not upload.filename:
        raise HTTPException(status_code=400, detail=f"{field_name} filename is required")
    if not upload.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail=f"{field_name} must have a .pdf extension")
    if upload.content_type and upload.content_type != "application/pdf":
        raise HTTPException(
            status_code=400,
            detail=f"{field_name} must have content type application/pdf",
        )


def extract_uploaded_pdf(upload: UploadFile, field_name: str):
    validate_pdf_upload(upload, field_name)
    try:
        return extract_pdf_text(upload.file)
    except (InvalidPDFError, CorruptedPDFError) as exc:
        raise HTTPException(status_code=400, detail=f"{field_name}: {exc}") from exc
    except NoExtractableTextError as exc:
        raise HTTPException(status_code=422, detail=f"{field_name}: {exc}") from exc
    except PDFExtractionError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"{field_name}: PDF text extraction could not provide usable text",
        ) from exc


@app.post("/compare")
async def compare(request: CompareRequest):
    validate_request(request)
    result = analyze_documents(
        request.suspicious_text,
        request.source_text,
        threshold=request.threshold,
    )
    return {
        "success": True,
        "total_matches": count_matches(result),
        "matches": result,
    }


@app.post("/analyze-document")
async def analyze_document(request: CompareRequest):
    validate_request(request)
    results = analyze_documents_fusion(
        request.suspicious_text,
        request.source_text,
        include_offsets=True,
    )
    passages = build_passages(results)
    return {
        "success": True,
        "total_matches": count_matches(results),
        "matches": results,
        "passages": passages,
        "plagiarism_percentage": calculate_plagiarism_percentage(
            passages,
            len(request.suspicious_text),
        ),
    }


@app.post("/analyze-pdf")
async def analyze_pdf(
    suspicious_pdf: UploadFile = File(...),
    source_pdf: UploadFile = File(...),
):
    suspicious_text = extract_uploaded_pdf(suspicious_pdf, "suspicious_pdf")
    source_text = extract_uploaded_pdf(source_pdf, "source_pdf")
    results = analyze_documents_fusion(
        suspicious_text,
        source_text,
        include_offsets=True,
    )
    passages = build_passages(results)
    return {
        "success": True,
        "total_matches": count_matches(results),
        "matches": results,
        "passages": passages,
        "plagiarism_percentage": calculate_plagiarism_percentage(
            passages,
            len(suspicious_text),
        ),
        "suspicious_text": suspicious_text,
    }


@app.get("/health")
async def health():
    status = health_status()
    return {
        "status": "ok",
        "model_loaded": status["model_loaded"],
        "fine_tuned_model_loaded": status["fine_tuned_model_loaded"],
        "fusion_ready": status["fusion_ready"],
        "error": status["model_error"] or status["fine_tuned_model_error"],
    }
