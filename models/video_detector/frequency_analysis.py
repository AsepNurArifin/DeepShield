import torch
import torch.nn as nn
import torch.fft
import numpy as np


class FrequencyDomainAnalyzer(nn.Module):
    def __init__(self, feature_dim: int = 512):
        super().__init__()
        self.fft_fc = nn.Linear(feature_dim, feature_dim)
        self.high_freq_attention = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fft_features = self._compute_fft_features(x)
        attended = self.fft_fc(fft_features)
        attention_weights = self.high_freq_attention(attended)
        return x + (attended * attention_weights)

    def _compute_fft_features(self, x: torch.Tensor) -> torch.Tensor:
        fft = torch.fft.fft2(x)
        fft_shifted = torch.fft.fftshift(fft)
        magnitude = torch.abs(fft_shifted)
        phase = torch.angle(fft_shifted)
        high_freq_mask = self._create_high_pass_mask(x.shape[-2:], x.device)
        high_freq_magnitude = magnitude * high_freq_mask
        return torch.cat([
            torch.mean(high_freq_magnitude, dim=[2, 3]),
            torch.std(high_freq_magnitude, dim=[2, 3]),
            torch.mean(magnitude, dim=[2, 3]),
            torch.std(magnitude, dim=[2, 3]),
        ], dim=1)

    def _create_high_pass_mask(self, shape: tuple, device: torch.device) -> torch.Tensor:
        h, w = shape
        cy, cx = h // 2, w // 2
        y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
        radius = min(h, w) // 4
        mask = ((y - cy) ** 2 + (x - cx) ** 2) > radius ** 2
        return mask.float().unsqueeze(0).unsqueeze(0)


class FFTArtifactDetector(nn.Module):
    def __init__(self, input_channels: int = 3):
        super().__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(input_channels * 2, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        fft = torch.fft.fft2(x)
        fft_shifted = torch.fft.fftshift(fft)
        magnitude = torch.log(torch.abs(fft_shifted) + 1e-8)
        combined = torch.cat([x, magnitude], dim=1)
        return self.conv_layers(combined)
