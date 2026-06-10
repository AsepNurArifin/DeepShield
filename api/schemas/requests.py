from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from enum import Enum


class MediaType(str, Enum):
    VIDEO = "video"
    AUDIO = "audio"
    IMAGE = "image"


class AnalyzeRequest(BaseModel):
    file_path: str = Field(..., description="Path to the media file")
    claim_text: Optional[str] = Field(None, description="Optional claim text for fact-checking", max_length=1000)
    media_type: MediaType = MediaType.VIDEO
    return_explainability: bool = True


class FactCheckRequest(BaseModel):
    claim_text: str = Field(..., description="Claim text to verify", max_length=1000)
    media_path: Optional[str] = None


class BatchFactCheckRequest(BaseModel):
    claims: List[str] = Field(..., description="List of claims to verify")


class VerdictEnum(str, Enum):
    REAL = "REAL"
    FAKE = "FAKE"
    TRUE = "True"
    FALSE = "False"
    PARTIALLY_TRUE = "Partially True"
    UNVERIFIABLE = "Unverifiable"


class EvidenceItem(BaseModel):
    text: str
    source: str
    credibility_score: float
    date: str = ""
    distance: float = 0.0


class ExplainabilityResult(BaseModel):
    method: str
    has_heatmap: bool = False
    has_attention_map: bool = False
