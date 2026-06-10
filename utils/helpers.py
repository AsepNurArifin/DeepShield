from pathlib import Path
from typing import List, Optional
import json
import yaml


def load_config(path: str) -> dict:
    path = Path(path)
    if path.suffix in [".yaml", ".yml"]:
        with open(path) as f:
            return yaml.safe_load(f)
    elif path.suffix == ".json":
        with open(path) as f:
            return json.load(f)
    raise ValueError(f"Unsupported config format: {path.suffix}")


def save_config(config: dict, path: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix in [".yaml", ".yml"]:
        with open(path, "w") as f:
            yaml.dump(config, f, default_flow_style=False)
    elif path.suffix == ".json":
        with open(path, "w") as f:
            json.dump(config, f, indent=2)


def list_video_files(directory: str, extensions: List[str] = None) -> List[Path]:
    if extensions is None:
        extensions = [".mp4", ".avi", ".mov", ".mkv"]
    directory = Path(directory)
    return [f for f in directory.iterdir() if f.suffix.lower() in extensions]


def ensure_dir(path: str) -> Path:
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)


def format_bytes(size: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TB"
