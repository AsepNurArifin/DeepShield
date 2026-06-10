import pytest
import torch
import numpy as np
from models.video_detector import (
    SpatialFeatureExtractor,
    TemporalTransformer,
    FrequencyDomainAnalyzer,
    HybridVideoDetector,
    DeepfakeDetector,
)


class TestSpatialFeatureExtractor:
    def test_output_shape(self):
        extractor = SpatialFeatureExtractor("efficientnet-b0", pretrained=False)
        x = torch.randn(2, 3, 224, 224)
        out = extractor(x)
        assert out.shape[1] == extractor.feature_dim

    def test_different_backbones(self):
        for backbone in ["efficientnet-b0", "efficientnet-b4"]:
            extractor = SpatialFeatureExtractor(backbone, pretrained=False)
            x = torch.randn(1, 3, 224, 224)
            out = extractor(x)
            assert out.shape[1] == extractor.feature_dim


class TestTemporalTransformer:
    def test_output_shape(self):
        model = TemporalTransformer(input_dim=128, hidden_dim=256, num_heads=4, num_layers=2)
        x = torch.randn(2, 10, 128)
        out = model(x)
        assert out.shape == (2, 1)

    def test_batched_sequences(self):
        model = TemporalTransformer(input_dim=64, hidden_dim=128, num_heads=2, num_layers=1)
        for batch_size in [1, 4, 8]:
            x = torch.randn(batch_size, 5, 64)
            out = model(x)
            assert out.shape[0] == batch_size


class TestFrequencyDomainAnalyzer:
    def test_output_shape(self):
        analyzer = FrequencyDomainAnalyzer(128)
        x = torch.randn(2, 5, 128)
        out = analyzer(x)
        assert out.shape == x.shape


class TestHybridVideoDetector:
    def test_forward_pass(self):
        detector = HybridVideoDetector(backbone="efficientnet-b0", transformer_dim=256, num_heads=4, num_layers=2)
        frames = torch.randn(1, 8, 3, 224, 224)
        output = detector(frames)
        assert "logits" in output
        assert "features" in output


class TestDeepfakeDetector:
    def test_predict_output(self):
        detector = DeepfakeDetector({"backbone": "efficientnet-b0", "transformer_dim": 256, "num_heads": 4, "num_layers": 2})
        frames = torch.randn(1, 4, 3, 224, 224)
        result = detector.predict(frames)
        assert "prediction" in result
        assert "confidence" in result
        assert "is_fake" in result
        assert result["prediction"].shape == (1, 1)
