from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shm.models import model_sources  # noqa: E402
from shm.pipeline import dataset_status, run_pipeline  # noqa: E402

app = FastAPI(title="SHM results", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class RunRequest(BaseModel):
    site: str = "grant"
    sensor: str = "Strain(1)"
    include_deep: bool = False


@app.get("/health")
@app.get("/api/health")
def health():
    return {"ok": True, "service": "shm"}


@app.get("/results")
@app.get("/api/results")
def results():
    return dataset_status()


@app.get("/models/source")
@app.get("/api/models/source")
def models_source():
    return model_sources()


@app.post("/pipeline/run")
@app.post("/api/pipeline/run")
def pipeline_run(body: RunRequest):
    try:
        return run_pipeline(body.site, body.sensor, include_deep=body.include_deep)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:
        raise HTTPException(500, str(exc)) from exc
