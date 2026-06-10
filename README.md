# DeepShield AI

**Sistem Deteksi Deepfake & Verifikasi Misinformasi Berbasis Hybrid CNN-Transformer & Multimodal AI**

## Fitur Utama

- **Video Deepfake Detection** — CNN (EfficientNet/XceptionNet) + Vision Transformer dengan frequency domain analysis
- **Audio Deepfake Detection** — Wav2Vec 2.0 / HuBERT + Mel-Spectrogram ResNet
- **Cross-Modal Sync Analysis** — Lip-sync detection + rPPG signal analysis
- **Multimodal Fact-Checking** — CLIP/SigLIP + RoBERTa + RAG pipeline dengan multi-source triangulation
- **Explainability** — GradCAM, LIME, Attention Rollout visualizations
- **REST API** — FastAPI dengan async processing

## Struktur Proyek

```
DeepShield_AI/
├── config/              # Konfigurasi dan constants
├── data/
│   ├── preprocessing/   # Face detection, frame & audio extraction
│   └── datasets/        # Dataset loaders
├── models/
│   ├── video_detector/  # CNN backbone, Transformer, Frequency Analysis, Hybrid model
│   ├── audio_detector/  # Wav2Vec2, HuBERT, Mel-Spec ResNet
│   ├── sync_analyzer/   # Lip-sync detection, rPPG analysis
│   ├── fact_checker/    # Multimodal encoder, Retrieval (RAG), Verdict layer
│   └── explainability/  # GradCAM, LIME, Attention Rollout
├── pipeline/            # Video pipeline, Fact-check pipeline, Fusion layer
├── api/                 # FastAPI routes, schemas, middleware
├── training/            # Trainer, Adversarial training, Evaluator
├── experiments/         # Experiment configs (baseline, hybrid, adversarial)
├── tests/               # Unit tests
└── utils/               # Logger, helpers
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run API server
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000

# Run tests
pytest tests/
```

## API Endpoints

| Method | Path | Deskripsi |
|--------|------|-----------|
| GET | `/health` | Health check |
| GET | `/` | Root info |
| POST | `/detect/` | Analyze media file (upload) |
| POST | `/detect/analyze` | Analyze media by path |
| POST | `/factcheck/` | Verify a claim |
| POST | `/factcheck/batch` | Batch verify claims |

## Target Metrik

| Metrik | Target |
|--------|--------|
| AUC-ROC Closed-Set | ≥ 0.98 |
| AUC Cross-Dataset | ≥ 0.85 |
| Compression Robustness | ≥ 0.90 |
| Adversarial Robustness | ≥ 0.80 |
| Fact-Check F1-Score | ≥ 0.82 |
| Inference Latency | ≤ 500ms (GPU A100) |
