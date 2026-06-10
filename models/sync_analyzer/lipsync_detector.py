import torch
import torch.nn as nn
import torch.nn.functional as F


class LipsyncDetector(nn.Module):
    def __init__(self, audio_dim: int = 768, visual_dim: int = 512, hidden_dim: int = 256):
        super().__init__()
        self.audio_proj = nn.Linear(audio_dim, hidden_dim)
        self.visual_proj = nn.Linear(visual_dim, hidden_dim)
        self.cross_attention = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        self.sync_classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, audio_features: torch.Tensor, visual_features: torch.Tensor) -> torch.Tensor:
        audio_proj = self.audio_proj(audio_features).unsqueeze(1)
        visual_proj = self.visual_proj(visual_features).unsqueeze(1)
        attn_out, _ = self.cross_attention(audio_proj, visual_proj, visual_proj)
        attn_out = attn_out.squeeze(1)
        return torch.sigmoid(self.sync_classifier(attn_out))


class rPPGAnalyzer(nn.Module):
    def __init__(self, temporal_dim: int = 128):
        super().__init__()
        self.conv1d = nn.Sequential(
            nn.Conv1d(3, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 128, kernel_size=5, padding=2),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Conv1d(128, temporal_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(temporal_dim),
            nn.ReLU(),
        )
        self.temporal_encoder = nn.LSTM(temporal_dim, 64, bidirectional=True, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, face_patches: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, c, h, w = face_patches.shape
        spatial_mean = face_patches.mean(dim=[3, 4])
        rppg_signal = spatial_mean.permute(0, 2, 1)
        features = self.conv1d(rppg_signal)
        features = features.permute(0, 2, 1)
        lstm_out, (hidden, cell) = self.temporal_encoder(features)
        combined = torch.cat([hidden[-2], hidden[-1]], dim=1)
        return torch.sigmoid(self.classifier(combined))


class CrossModalSyncAnalyzer(nn.Module):
    def __init__(self, audio_dim: int = 768, visual_dim: int = 512):
        super().__init__()
        self.lipsync = LipsyncDetector(audio_dim, visual_dim)
        self.rppg = rPPGAnalyzer()
        self.fusion = nn.Sequential(
            nn.Linear(2, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(
        self,
        audio_features: torch.Tensor,
        visual_features: torch.Tensor,
        face_patches: torch.Tensor = None
    ) -> dict:
        lipsync_score = self.lipsync(audio_features, visual_features)
        rppg_score = None
        if face_patches is not None:
            rppg_score = self.rppg(face_patches)
            combined = torch.cat([lipsync_score, rppg_score], dim=1)
            sync_score = self.fusion(combined)
        else:
            sync_score = lipsync_score

        return {
            "sync_score": torch.sigmoid(sync_score),
            "lipsync_score": lipsync_score,
            "rppg_score": rppg_score,
        }
