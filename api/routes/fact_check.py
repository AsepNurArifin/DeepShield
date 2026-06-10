from fastapi import APIRouter, HTTPException
from typing import List
import uuid
from api.schemas.requests import FactCheckRequest, BatchFactCheckRequest
from api.schemas.responses import FactCheckResult
from pipeline.fact_check_pipeline import FactCheckPipeline
from utils.logger import logger

router = APIRouter(prefix="/factcheck", tags=["fact-check"])
pipeline = FactCheckPipeline()


@router.post("/", response_model=FactCheckResult)
async def verify_claim(request: FactCheckRequest):
    request_id = str(uuid.uuid4())[:8]
    try:
        result = pipeline.process_claim(request.claim_text, request.media_path)
        logger.info(f"FactCheck {request_id}: verdict={result['verdict']}, confidence={result['overall_confidence']}")
        return result
    except Exception as e:
        logger.error(f"FactCheck {request_id} failed: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/batch", response_model=List[FactCheckResult])
async def batch_verify(request: BatchFactCheckRequest):
    try:
        results = pipeline.batch_process(request.claims)
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
