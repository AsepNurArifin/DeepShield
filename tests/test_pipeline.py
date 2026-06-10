import pytest
from pipeline.video_pipeline import VideoPipeline
from pipeline.fact_check_pipeline import FactCheckPipeline
from pipeline.fusion_layer import FusionLayer, DeepShieldPipeline


class TestFusionLayer:
    def test_fuse_detection_only(self):
        fusion = FusionLayer()
        det_result = {"is_fake": True, "confidence": 0.85}
        result = fusion.fuse_results(det_result)
        assert result["is_fake"] == True
        assert "verdict" in result
        assert "requires_human_review" in result

    def test_fuse_both(self):
        fusion = FusionLayer()
        det_result = {"is_fake": True, "confidence": 0.85}
        fc_result = {
            "overall_confidence": "High",
            "requires_human_review": False,
            "verdict": "True",
            "triangulation": True,
        }
        result = fusion.fuse_results(det_result, fc_result)
        assert "detection" in result
        assert "fact_check" in result


class TestFactCheckPipeline:
    def test_process_claim_structure(self):
        pipeline = FactCheckPipeline()
        result = pipeline.process_claim("Test claim about technology")
        assert "claim" in result
        assert "verdict" in result
        assert "overall_confidence" in result
        assert "requires_human_review" in result


class TestDeepShieldPipeline:
    def test_init(self):
        pipeline = DeepShieldPipeline()
        assert pipeline.video_pipeline is not None
        assert pipeline.factcheck_pipeline is not None
        assert pipeline.fusion is not None
