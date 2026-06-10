from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from api.schemas.requests import VerdictEnum, EvidenceItem, ExplainabilityResult


class ConfidenceScores(BaseModel):
    REAL: float = 0.0
    FAKE: float = 0.0


class DetectionResult(BaseModel):
    is_fake: bool
    confidence: float
    video_score: Optional[float] = None
    audio_score: Optional[float] = None
    sync_score: Optional[float] = None
    explainability: Optional[ExplainabilityResult] = None
    status: str = "completed"


class FactCheckResult(BaseModel):
    claim: str
    verdict: str
    confidence_scores: Dict[str, float]
    evidence: List[EvidenceItem]
    triangulation: bool
    overall_confidence: str
    requires_human_review: bool
    credibility_assessment: Optional[Dict[str, Any]] = None


class AnalyzeResponse(BaseModel):
    is_fake: bool
    overall_confidence: float
    verdict: str
    requires_human_review: bool
    detection: DetectionResult
    fact_check: Optional[FactCheckResult] = None
    pipeline_version: str
    request_id: str = ""


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str = "1.0.0"
    gpu_available: bool = False
    uptime: str = ""
