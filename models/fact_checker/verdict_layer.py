import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Dict
from config.constants import VERDICT_LABELS


class VerdictLayer(nn.Module):
    def __init__(self, input_dim: int = 512, hidden_dim: int = 256):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, len(VERDICT_LABELS))
        )

    def forward(self, fused_features: torch.Tensor) -> torch.Tensor:
        return self.classifier(fused_features)


class FactChecker(nn.Module):
    def __init__(self):
        super().__init__()
        from models.fact_checker.multimodal_encoder import MultimodalEncoder
        from models.fact_checker.retrieval import RetrievalModule, SourceCredibilityScorer

        self.multimodal_encoder = MultimodalEncoder()
        self.verdict_layer = VerdictLayer()
        self.retrieval = RetrievalModule()
        self.credibility_scorer = SourceCredibilityScorer()

    def forward(
        self,
        claim_text: str,
        pixel_values: torch.Tensor = None,
        input_ids: torch.Tensor = None,
        attention_mask: torch.Tensor = None
    ) -> Dict:
        encoding = self.multimodal_encoder(pixel_values, input_ids, attention_mask)

        if encoding["fused_features"] is not None:
            features = encoding["fused_features"]
        elif encoding["text_features"] is not None:
            features = encoding["text_features"]
        else:
            raise ValueError("No input features provided")

        verdict_logits = self.verdict_layer(features)
        verdict_probs = F.softmax(verdict_logits, dim=-1)

        retrieved_docs = self.retrieval.multi_source_retrieval(claim_text)

        return {
            "claim": claim_text,
            "verdict": VERDICT_LABELS[verdict_probs.argmax().item()],
            "confidence_scores": {
                label: float(prob)
                for label, prob in zip(VERDICT_LABELS, verdict_probs[0])
            },
            "evidence": retrieved_docs,
            "triangulation": len(set(d.get("source") for d in retrieved_docs)) >= 3,
        }

    def verify_claim(
        self,
        claim_text: str,
        media_path: str = None
    ) -> Dict:
        self.eval()
        with torch.no_grad():
            result = self.forward(claim_text)
            result["credibility_assessment"] = {
                "sources_checked": len(result["evidence"]),
                "independent_sources": len(set(d.get("source") for d in result["evidence"])),
                "average_credibility": (
                    sum(d.get("credibility_score", 0) for d in result["evidence"]) /
                    max(len(result["evidence"]), 1)
                ) if result["evidence"] else 0,
            }
            return result
