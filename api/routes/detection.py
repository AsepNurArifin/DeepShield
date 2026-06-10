from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from typing import Optional
import uuid
from pathlib import Path
from config import settings
from api.schemas.requests import AnalyzeRequest, MediaType
from api.schemas.responses import AnalyzeResponse, DetectionResult
from pipeline.fusion_layer import DeepShieldPipeline
from utils.logger import logger

router = APIRouter(prefix="/detect", tags=["detection"])
pipeline = DeepShieldPipeline()


@router.post("/", response_model=AnalyzeResponse)
async def analyze_media(
    file: UploadFile = File(...),
    claim_text: Optional[str] = Form(None),
    return_explainability: bool = Form(True),
):
    request_id = str(uuid.uuid4())[:8]
    file_ext = Path(file.filename).suffix.lower()

    if file_ext in settings.ALLOWED_VIDEO_EXTENSIONS:
        media_type = MediaType.VIDEO
    elif file_ext in settings.ALLOWED_IMAGE_EXTENSIONS:
        media_type = MediaType.IMAGE
    elif file_ext in settings.ALLOWED_AUDIO_EXTENSIONS:
        media_type = MediaType.AUDIO
    else:
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {file_ext}")

    file_path = settings.UPLOAD_DIR / f"{request_id}{file_ext}"
    with open(file_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        if media_type in [MediaType.VIDEO, MediaType.IMAGE]:
            result = pipeline.analyze_video(str(file_path), claim_text)
        else:
            result = pipeline.analyze_audio(str(file_path), claim_text)

        result["request_id"] = request_id
        logger.info(f"Request {request_id}: verdict={result['verdict']}, confidence={result['overall_confidence']:.4f}")
        return result

    except Exception as e:
        logger.error(f"Request {request_id} failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if file_path.exists():
            file_path.unlink()


@router.post("/analyze", response_model=AnalyzeResponse)
async def analyze_by_path(request: AnalyzeRequest):
    request_id = str(uuid.uuid4())[:8]
    file_path = Path(request.file_path)

    if not file_path.exists():
        raise HTTPException(status_code=404, detail="File not found")

    try:
        if request.media_type in [MediaType.VIDEO, MediaType.IMAGE]:
            result = pipeline.analyze_video(str(file_path), request.claim_text)
        else:
            result = pipeline.analyze_audio(str(file_path), request.claim_text)

        result["request_id"] = request_id
        return result

    except Exception as e:
        logger.error(f"Request {request_id} failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
