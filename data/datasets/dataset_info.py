from pathlib import Path
from typing import Dict, List, Optional
from config import settings, constants


DATASET_INFO: Dict[str, Dict] = {
    "FaceForensics++": {
        "path": constants.FFPP_DIR,
        "size": constants.FFPP_SIZE,
        "type": "video",
        "description": "Benchmark standar deepfake detection - 4 metode manipulasi",
        "classes": ["real", "fake"],
        "num_faces": 1000,
    },
    "Celeb-DF v2": {
        "path": constants.CELEB_DF_DIR,
        "size": constants.CELEB_DF_SIZE,
        "type": "video",
        "description": "High-quality celebrity deepfakes",
        "classes": ["real", "fake"],
        "num_faces": 590,
    },
    "DFDC": {
        "path": constants.DFDC_DIR,
        "size": constants.DFDC_SIZE,
        "type": "video",
        "description": "Skala besar, beragam kondisi",
        "classes": ["real", "fake"],
        "num_faces": 100000,
    },
    "ASVspoof 2021": {
        "path": constants.ASVSPOOF_DIR,
        "size": constants.ASVSPOOF_SIZE,
        "type": "audio",
        "description": "Voice spoofing benchmark resmi",
        "classes": ["bonafide", "spoof"],
        "num_samples": 100000,
    },
    "FakeSV": {
        "path": constants.FAKE_SV_DIR,
        "size": 1000,
        "type": "multimodal",
        "description": "Verifikasi klaim video sosmed",
        "classes": ["true", "false"],
        "num_claims": 1000,
    },
}


def get_dataset_info(name: str) -> Optional[Dict]:
    return DATASET_INFO.get(name)


def list_available_datasets() -> List[str]:
    available = []
    for name, info in DATASET_INFO.items():
        if info["path"].exists():
            available.append(name)
    return available


def get_training_datasets() -> List[str]:
    return ["FaceForensics++", "Celeb-DF v2", "DFDC"]


def get_evaluation_datasets() -> List[str]:
    return ["FaceForensics++", "Celeb-DF v2", "ASVspoof 2021", "FakeSV"]


def get_dataset_stats() -> Dict:
    return {
        name: {"size": info["size"], "type": info["type"]}
        for name, info in DATASET_INFO.items()
    }
