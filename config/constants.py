import os
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models" / "weights"

# Dataset paths
FFPP_DIR = DATA_DIR / "FaceForensics++"
CELEB_DF_DIR = DATA_DIR / "Celeb-DF"
DFDC_DIR = DATA_DIR / "DFDC"
ASVSPOOF_DIR = DATA_DIR / "ASVspoof"
FAKE_SV_DIR = DATA_DIR / "FakeSV"

# Model weights
EFFICIENTNET_WEIGHTS = MODELS_DIR / "efficientnet_b4.pth"
VIT_WEIGHTS = MODELS_DIR / "vit_base.pth"
WAV2VEC_WEIGHTS = MODELS_DIR / "wav2vec2_base.pth"
HUBERT_WEIGHTS = MODELS_DIR / "hubert_base.pth"
CLIP_WEIGHTS = MODELS_DIR / "clip_vit.pth"

# Dataset sizes
FFPP_SIZE = 1000
CELEB_DF_SIZE = 590
DFDC_SIZE = 100000
ASVSPOOF_SIZE = 100000

# Class labels
CLASSES = ["REAL", "FAKE"]
VERDICT_LABELS = ["True", "False", "Partially True", "Unverifiable"]

# Explainability methods
EXPLAINABILITY_METHODS = ["gradcam", "lime", "attention_rollout"]

# Color codes for visualization
COLOR_MAP = {
    "REAL": (0, 255, 0),
    "FAKE": (0, 0, 255),
    "LOW_CONFIDENCE": (255, 165, 0),
}

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(BASE_DIR / "uploads", exist_ok=True)
os.makedirs(BASE_DIR / "logs", exist_ok=True)
