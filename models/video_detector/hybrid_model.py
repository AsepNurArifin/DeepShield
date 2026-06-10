import torch
import torch.nn as nn
from models.video_detector.cnn_backbone import SpatialFeatureExtractor
from models.video_detector.transformer import TemporalTransformer
from models.video_detector.frequency_analysis import FrequencyDomainAnalyzer
from config import settings


class HybridVideoDetector(nn.Module):
    def __init__(
        self,
        backbone: str = "efficientnet-b4",
        transformer_dim: int = 768,
        num_heads: int = 8,
        num_layers: int = 4,
        dropout: float = 0.2
    ):
        super().__init__()
        self.spatial_extractor = SpatialFeatureExtractor(backbone, pretrained=True)
        self.freq_analyzer = FrequencyDomainAnalyzer(self.spatial_extractor.feature_dim)
        self.temporal_model = TemporalTransformer(
            input_dim=self.spatial_extractor.feature_dim,
            hidden_dim=transformer_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            dropout=dropout
        )
        self.audio_video_fusion = nn.Sequential(
            nn.Linear(transformer_dim + 128, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 1)
        )

    def forward(
        self,
        frames: torch.Tensor,
        audio_features: torch.Tensor = None
    ) -> dict:
        batch_size, seq_len, c, h, w = frames.shape
        frames_flat = frames.view(batch_size * seq_len, c, h, w)
        spatial_feats = self.spatial_extractor(frames_flat)
        spatial_feats = spatial_feats.view(batch_size, seq_len, -1)
        freq_feats = self.freq_analyzer(spatial_feats)
        temporal_out = self.temporal_model(freq_feats)

        if audio_features is not None:
            output = self.audio_video_fusion(torch.cat([temporal_out, audio_features], dim=1))
        else:
            output = torch.sigmoid(temporal_out)

        return {"logits": output, "features": freq_feats}


class DeepfakeDetector(nn.Module):
    def __init__(self, config: dict = None):
        super().__init__()
        self.config = config or {}
        self.video_detector = HybridVideoDetector(
            backbone=self.config.get("backbone", settings.CNN_BACKBONE),
            transformer_dim=self.config.get("transformer_dim", 768),
            num_heads=self.config.get("num_heads", 8),
            num_layers=self.config.get("num_layers", 4),
        )
        self.audio_detector = None
        self.sync_analyzer = None

    def set_audio_detector(self, detector: nn.Module):
        self.audio_detector = detector

    def set_sync_analyzer(self, analyzer: nn.Module):
        self.sync_analyzer = analyzer

    def forward(self, frames: torch.Tensor, audio: torch.Tensor = None) -> dict:
        output = self.video_detector(frames, audio)
        return output

    def predict(self, frames: torch.Tensor, audio: torch.Tensor = None) -> dict:
        self.eval()
        with torch.no_grad():
            output = self.forward(frames, audio)
            probs = torch.sigmoid(output["logits"])
            predictions = (probs > settings.FAKE_THRESHOLD).float()
            return {
                "prediction": predictions,
                "confidence": probs,
                "is_fake": (probs > settings.FAKE_THRESHOLD).bool(),
            }
