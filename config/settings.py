from pydantic_settings import BaseSettings
from pathlib import Path
from typing import List


class Settings(BaseSettings):
    # Project
    PROJECT_NAME: str = "DeepShield AI"
    VERSION: str = "1.0.0"
    DEBUG: bool = False

    # Paths
    BASE_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    MODELS_DIR: Path = BASE_DIR / "models" / "weights"
    LOG_DIR: Path = BASE_DIR / "logs"
    UPLOAD_DIR: Path = BASE_DIR / "uploads"

    # Model configs
    CNN_BACKBONE: str = "efficientnet-b4"
    TRANSFER_LEARNING: bool = True
    PRETRAINED_WEIGHTS: bool = True
    IMAGE_SIZE: int = 224
    MAX_FRAMES: int = 300
    FPS: int = 30
    AUDIO_SAMPLE_RATE: int = 16000
    MAX_AUDIO_DURATION: int = 30

    # Thresholds
    FAKE_THRESHOLD: float = 0.5
    CONFIDENCE_THRESHOLD: float = 0.6
    LOW_CONFIDENCE_THRESHOLD: float = 0.3

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    MAX_UPLOAD_SIZE: int = 100_000_000
    ALLOWED_VIDEO_EXTENSIONS: List[str] = [".mp4", ".avi", ".mov", ".mkv"]
    ALLOWED_IMAGE_EXTENSIONS: List[str] = [".jpg", ".jpeg", ".png", ".webp"]
    ALLOWED_AUDIO_EXTENSIONS: List[str] = [".wav", ".mp3", ".flac", ".ogg"]
    CELERY_BROKER_URL: str = "redis://localhost:6379/0"
    CELERY_RESULT_BACKEND: str = "redis://localhost:6379/0"

    # RAG
    KNOWLEDGE_SOURCES: List[str] = [
        "https://news.google.com",
        "https://www.reuters.com",
        "https://apnews.com",
        "https://www.bbc.com/news",
    ]
    MAX_RETRIEVAL_RESULTS: int = 5
    MIN_SOURCES_TRIANGULATION: int = 3
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"

    # Training
    BATCH_SIZE: int = 32
    LEARNING_RATE: float = 1e-4
    NUM_EPOCHS: int = 50
    NUM_WORKERS: int = 4
    ACCELERATOR: str = "gpu"
    DEVICES: int = 1
    MIXED_PRECISION: str = "16-mixed"
    GRADIENT_CLIP_VAL: float = 1.0
    WEIGHT_DECAY: float = 1e-5

    # Adversarial
    ADVERSARIAL_EPSILON: float = 8.0
    ADVERSARIAL_ALPHA: float = 2.0
    ADVERSARIAL_STEPS: int = 7
    CERTIFIED_RADIUS: float = 0.1

    # Evaluation
    TARGET_AUC_CLOSED: float = 0.98
    TARGET_AUC_CROSS: float = 0.85
    TARGET_COMPRESSION_ACC: float = 0.90
    TARGET_ADVERSARIAL_ACC: float = 0.80
    TARGET_FACTCHECK_F1: float = 0.82
    TARGET_LATENCY_MS: int = 500
    TARGET_CONCURRENT_REQUESTS: int = 50
    TARGET_UPTIME: float = 99.5

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
