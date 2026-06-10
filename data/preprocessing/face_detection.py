import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple
import torch
from config import settings


class FaceDetector:
    def __init__(self, detector_type: str = "retinaface"):
        self.detector_type = detector_type
        self.detector = self._initialize_detector()

    def _initialize_detector(self):
        if self.detector_type == "mtcnn":
            from facenet_pytorch import MTCNN
            return MTCNN(keep_all=True, device="cuda" if torch.cuda.is_available() else "cpu")
        elif self.detector_type == "retinaface":
            from retinaface import RetinaFace
            return RetinaFace
        return None

    def detect_faces(self, image: np.ndarray) -> List[dict]:
        if self.detector_type == "mtcnn":
            boxes, probs = self.detector.detect(image)
            if boxes is None:
                return []
            return [{"box": box.tolist(), "confidence": prob.item()} for box, prob in zip(boxes, probs) if prob is not None]
        elif self.detector_type == "retinaface":
            result = self.detector.detect_faces(image)
            faces = []
            for face in result.values():
                bbox = face["facial_area"]
                confidence = face["score"]
                faces.append({"box": [bbox[0], bbox[1], bbox[2] - bbox[0], bbox[3] - bbox[1]], "confidence": confidence})
            return faces
        return []

    def extract_face_roi(self, image: np.ndarray, box: List[float]) -> np.ndarray:
        x, y, w, h = [int(v) for v in box]
        x, y = max(0, x), max(0, y)
        face = image[y:y + h, x:x + w]
        if face.size == 0:
            return None
        return cv2.resize(face, (settings.IMAGE_SIZE, settings.IMAGE_SIZE))


class FrameExtractor:
    def __init__(self, fps: int = None):
        self.fps = fps or settings.FPS

    def extract_frames(self, video_path: str, max_frames: int = None) -> List[np.ndarray]:
        max_frames = max_frames or settings.MAX_FRAMES
        cap = cv2.VideoCapture(video_path)
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        frame_interval = max(1, int(original_fps / self.fps))
        frames = []
        count = 0

        while True:
            ret, frame = cap.read()
            if not ret or len(frames) >= max_frames:
                break
            if count % frame_interval == 0:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            count += 1

        cap.release()
        return frames

    def extract_aligned_faces(self, video_path: str, face_detector: FaceDetector) -> List[List[np.ndarray]]:
        frames = self.extract_frames(video_path)
        all_faces = []
        for frame in frames:
            faces = face_detector.detect_faces(frame)
            face_rois = [face_detector.extract_face_roi(frame, f["box"]) for f in faces]
            all_faces.append([f for f in face_rois if f is not None])
        return all_faces
