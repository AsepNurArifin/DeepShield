import torch
import torch.nn as nn
from typing import Dict, List, Optional, Union
from config import settings
from pipeline.video_pipeline import VideoPipeline
from pipeline.fact_check_pipeline import FactCheckPipeline
from models.video_detector import DeepfakeDetector
from models.fact_checker import FactChecker


class FusionLayer:
    def __init__(self):
        self.detection_weight = 0.6
        self.factcheck_weight = 0.4

    def fuse_results(self, detection_result: Dict, factcheck_result: Dict = None) -> Dict:
        is_fake = detection_result.get("is_fake", None)
        confidence = detection_result.get("confidence", 0.0)

        if factcheck_result:
            combined_confidence = (
                self.detection_weight * confidence +
                self.factcheck_weight * (1 - factcheck_result.get("overall_confidence") == "High")
            )
            is_fake = combined_confidence > settings.FAKE_THRESHOLD

            return {
                "is_fake": bool(is_fake),
                "overall_confidence": float(combined_confidence),
                "detection": detection_result,
                "fact_check": factcheck_result,
                "verdict": "FAKE" if is_fake else "REAL",
                "requires_human_review": (
                    combined_confidence < settings.LOW_CONFIDENCE_THRESHOLD or
                    factcheck_result.get("requires_human_review", False)
                )
            }

        return {
            "is_fake": bool(is_fake),
            "overall_confidence": float(confidence),
            "detection": detection_result,
            "verdict": "FAKE" if is_fake else "REAL",
            "requires_human_review": confidence < settings.LOW_CONFIDENCE_THRESHOLD,
        }


class DeepShieldPipeline:
    def __init__(
        self,
        video_detector: DeepfakeDetector = None,
        fact_checker: FactChecker = None
    ):
        self.video_pipeline = VideoPipeline(video_detector=video_detector)
        self.factcheck_pipeline = FactCheckPipeline(fact_checker=fact_checker)
        self.fusion = FusionLayer()

    def analyze_video(self, video_path: str, claim_text: str = None) -> Dict:
        detection_result = self.video_pipeline.process(video_path)

        factcheck_result = None
        if claim_text:
            factcheck_result = self.factcheck_pipeline.process_claim(claim_text, video_path)

        final_result = self.fusion.fuse_results(detection_result, factcheck_result)
        final_result["pipeline_version"] = settings.VERSION
        return final_result

    def analyze_image(self, image_path: str, claim_text: str = None) -> Dict:
        return self.analyze_video(image_path, claim_text)

    def analyze_audio(self, audio_path: str, claim_text: str = None) -> Dict:
        from models.audio_detector import AudioDeepfakeDetector
        from data.preprocessing.audio_extraction import AudioExtractor

        extractor = AudioExtractor()
        audio_data = extractor.load_audio(audio_path)
        waveform = torch.from_numpy(audio_data[0]).unsqueeze(0)

        detector = AudioDeepfakeDetector()
        result = detector.predict(waveform)

        detection_result = {
            "is_fake": bool(result["is_fake"].item()),
            "confidence": float(result["confidence"].item()),
            "audio_score": float(result["confidence"].item()),
            "status": "completed",
        }

        factcheck_result = None
        if claim_text:
            factcheck_result = self.factcheck_pipeline.process_claim(claim_text)

        final_result = self.fusion.fuse_results(detection_result, factcheck_result)
        final_result["pipeline_version"] = settings.VERSION
        return final_result
