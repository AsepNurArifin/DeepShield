from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes import health, detection, fact_check

app = FastAPI(
    title="DeepShield AI API",
    description="Deepfake Detection & Multimodal Fact-Checking API",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(detection.router)
app.include_router(fact_check.router)


@app.on_event("startup")
async def startup():
    from utils.logger import setup_logging
    from config.constants import MODELS_DIR, BASE_DIR
    setup_logging()
    (BASE_DIR / "uploads").mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)


@app.on_event("shutdown")
async def shutdown():
    pass
