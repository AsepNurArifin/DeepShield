import torch
import torch.nn as nn
from torchvision import models
from typing import Optional
from config import settings


class EfficientNetBackbone(nn.Module):
    def __init__(self, variant: str = "efficientnet-b4", pretrained: bool = True):
        super().__init__()
        self.variant = variant
        if variant == "efficientnet-b0":
            weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.efficientnet_b0(weights=weights)
            self.feature_dim = 1280
        elif variant == "efficientnet-b4":
            weights = models.EfficientNet_B4_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.efficientnet_b4(weights=weights)
            self.feature_dim = 1792
        else:
            weights = models.EfficientNet_B7_Weights.IMAGENET1K_V1 if pretrained else None
            self.backbone = models.efficientnet_b7(weights=weights)
            self.feature_dim = 2560

        self.backbone = nn.Sequential(*list(self.backbone.children())[:-2])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class XceptionNetBackbone(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.backbone = models.xception(weights=models.Xception_Weights.IMAGENET1K_V1 if pretrained else None)
        self.feature_dim = 2048
        self.backbone = nn.Sequential(*list(self.backbone.children())[:-1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)


class SpatialFeatureExtractor(nn.Module):
    def __init__(self, backbone_name: str = "efficientnet-b4", pretrained: bool = True):
        super().__init__()
        self.backbone_name = backbone_name
        if "efficientnet" in backbone_name:
            self.backbone = EfficientNetBackbone(backbone_name, pretrained)
        else:
            self.backbone = XceptionNetBackbone(pretrained)

        self.feature_dim = self.backbone.feature_dim
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        features = self.avg_pool(features)
        return features.flatten(1)
