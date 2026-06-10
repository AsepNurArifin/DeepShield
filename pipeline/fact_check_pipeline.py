import torch
import numpy as np
from typing import Dict
from config import settings
from models.fact_checker import FactChecker, RetrievalModule, SourceCredibilityScorer


class FactCheckPipeline:
    def __init__(self, fact_checker: FactChecker = None):
        self.fact_checker = fact_checker or FactChecker()
        self.retrieval = RetrievalModule()
        self.credibility_scorer = SourceCredibilityScorer()

    def process_claim(self, claim_text: str, media_path: str = None) -> Dict:
        result = self.fact_checker.verify_claim(claim_text, media_path)

        triangulation_ok = result.get("triangulation", False)
        avg_cred = result.get("credibility_assessment", {}).get("average_credibility", 0)
        high_confidence = result.get("confidence_scores", {}).get(result.get("verdict", ""), 0) > 0.7

        result["overall_confidence"] = "High" if (triangulation_ok and avg_cred > 0.7 and high_confidence) else (
            "Medium" if (triangulation_ok or avg_cred > 0.5) else "Low"
        )
        result["requires_human_review"] = result["overall_confidence"] == "Low"

        return result

    def batch_process(self, claims: list) -> list:
        return [self.process_claim(claim) for claim in claims]
