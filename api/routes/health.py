import time
from fastapi import APIRouter, HTTPException
from typing import Dict
from api.schemas.responses import HealthResponse
from config import settings
import torch

router = APIRouter(tags=["health"])

start_time = time.time()


@router.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        version=settings.VERSION,
        gpu_available=torch.cuda.is_available(),
        uptime=f"{time.time() - start_time:.2f}s",
    )


@router.get("/")
async def root():
    return {"message": "DeepShield AI - Deepfake Detection & Misinformation Verification API", "version": settings.VERSION}
