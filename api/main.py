"""
FastAPI application factory.
Sets up CORS, lifespan events, routers, static file serving, and exception handlers.
"""

import sys
from pathlib import Path
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.logging_config import setup_logging, get_logger
from api.routes import prediction, model_info
from api.dependencies import init_pipeline

logger = get_logger("api.main")


# ── Lifespan ───────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts at startup, clean up on shutdown."""
    setup_logging()
    logger.info("Starting House Price Prediction API…")

    try:
        init_pipeline()
        logger.info("Model loaded successfully")
    except FileNotFoundError:
        logger.warning("No trained model found — prediction endpoints will return errors. Run training first.")

    yield

    logger.info("Shutting down API")


# ── App factory ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="House Price Prediction API",
    description="Predict residential sale prices using the Ames Housing dataset and ML models.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow the frontend (served on same origin) and local dev
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(prediction.router)
app.include_router(model_info.router)

# Serve frontend static files
frontend_dir = PROJECT_ROOT / "frontend"
if frontend_dir.exists():
    app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend")


# ── Exception handlers ────────────────────────────────────────────────────────

@app.exception_handler(ValueError)
async def value_error_handler(request: Request, exc: ValueError):
    return JSONResponse(
        status_code=422,
        content={"detail": str(exc)},
    )


@app.exception_handler(RuntimeError)
async def runtime_error_handler(request: Request, exc: RuntimeError):
    return JSONResponse(
        status_code=503,
        content={"detail": str(exc)},
    )
