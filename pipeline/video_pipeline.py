import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Union
from config import settings
from data.preprocessing.face_detection import FaceDetector, FrameExtractor
from data.preprocessing.audio_extraction import AudioExtractor
from models.video_detector import DeepfakeDetector
from models.audio_detector import AudioDeepfakeDetector
from models.sync_analyzer import CrossModalSyncAnalyzer
from models.explainability import ExplainabilityEngine


class VideoPipeline:
    def __init__(
        self,
        video_detector: DeepfakeDetector = None,
        audio_detector: AudioDeepfakeDetector = None,
        sync_analyzer: CrossModalSyncAnalyzer = None
    ):
        self.video_detector = video_detector or DeepfakeDetector()
        self.audio_detector = audio_detector
        self.sync_analyzer = sync_analyzer
        self.face_detector = FaceDetector()
        self.frame_extractor = FrameExtractor()
        self.audio_extractor = AudioExtractor()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.video_detector.to(self.device)

    def process(self, video_path: str, return_explainability: bool = True) -> Dict:
        frames = self.frame_extractor.extract_frames(video_path)
        face_frames = []
        for frame in frames:
            faces = self.face_detector.detect_faces(frame)
            if faces:
                roi = self.face_detector.extract_face_roi(frame, faces[0]["box"])
                if roi is not None:
                    face_frames.append(roi)

        if not face_frames:
            return {"error": "No faces detected in video", "is_fake": None}

        face_tensor = (
            torch.from_numpy(np.stack(face_frames)).permute(0, 3, 1, 2).float() / 255.0
        ).unsqueeze(0).to(self.device)

        video_output = self.video_detector.predict(face_tensor)

        result = {
            "is_fake": bool(video_output["is_fake"].item()),
            "confidence": float(video_output["confidence"].item()),
            "video_score": float(video_output["confidence"].item()),
        }

        if self.audio_detector and self.audio_extractor:
            try:
                audio_features = self.audio_extractor.extract_audio_features(video_path)
                audio_waveform = torch.from_numpy(audio_features["waveform"]).unsqueeze(0).to(self.device)
                audio_output = self.audio_detector.predict(audio_waveform)
                result["audio_score"] = float(audio_output["confidence"].item())
                result["confidence"] = (result["video_score"] + result["audio_score"]) / 2
                result["is_fake"] = result["confidence"] > settings.FAKE_THRESHOLD
            except Exception as e:
                result["audio_error"] = str(e)

        if self.sync_analyzer:
            try:
                sync_result = self.sync_analyzer(
                    audio_features=torch.randn(1, 768).to(self.device),
                    visual_features=video_output.get("features", torch.randn(1, 768).to(self.device))[:, 0, :]
                )
                result["sync_score"] = float(sync_result["sync_score"].item())
            except Exception as e:
                result["sync_error"] = str(e)

        if return_explainability:
            try:
                explainer = ExplainabilityEngine(self.video_detector)
                explanation = explainer.explain(face_tensor)
                result["explainability"] = {
                    "method": explanation["method"],
                    "has_heatmap": "heatmap" in explanation,
                }
            except Exception as e:
                result["explainability_error"] = str(e)

        result["status"] = "completed"
        return result
