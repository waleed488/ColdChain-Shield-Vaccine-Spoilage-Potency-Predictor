"""
Simple FastAPI Backend for Cold-Chain Spoilage Predictor.
Uses Multiple Linear Regression (Potency Loss %) + KNN (Safe vs Spoiled).
Run with: python api.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT_DIR / "outputs"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

app = FastAPI(title="Cold-Chain Spoilage Predictor", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    cargo_type: Literal["Vaccine_mRNA", "Biologics", "Insulin", "Fresh_Produce"] = "Vaccine_mRNA"
    insulation_grade: Literal["Medical_VIP", "Enhanced", "Standard"] = "Standard"
    cargo_value_usd: float = Field(45000.0, ge=500.0, le=500000.0)
    transit_hours: float = Field(28.0, ge=1.0, le=96.0)
    ambient_temp_c: float = Field(35.0, ge=0.0, le=55.0)
    door_open_count: int = Field(4, ge=0, le=20)
    cooling_unit_age_yrs: float = Field(6.0, ge=0.0, le=20.0)
    max_temp_c: float = Field(11.5, ge=0.0, le=30.0)


def load_state() -> dict:
    return {
        "artifacts": joblib.load(OUTPUT_DIR / "artifacts.joblib"),
        "metrics": json.loads((OUTPUT_DIR / "metrics_summary.json").read_text()),
    }


STATE = load_state()


@app.get("/api/overview")
def get_overview():
    return {"metrics": STATE["metrics"]}


@app.post("/api/predict")
def predict_shipment(req: PredictionRequest):
    max_temp_c = float(req.max_temp_c)
    mean_temp_c = round(4.0 + 0.35 * max(0.0, max_temp_c - 4.0), 2)
    cumulative_degree_mins = round(max(0.0, max_temp_c - 8.0) * 180.0, 1)

    sample_df = pd.DataFrame(
        [
            {
                "cargo_type": req.cargo_type,
                "insulation_grade": req.insulation_grade,
                "cargo_value_usd": float(req.cargo_value_usd),
                "transit_hours": float(req.transit_hours),
                "ambient_temp_c": float(req.ambient_temp_c),
                "door_open_count": int(req.door_open_count),
                "cooling_unit_age_yrs": float(req.cooling_unit_age_yrs),
                "mean_temp_c": mean_temp_c,
                "max_temp_c": max_temp_c,
                "cumulative_degree_mins": cumulative_degree_mins,
            }
        ]
    )

    art = STATE["artifacts"]
    X_scaled = art["preprocessor"].transform(sample_df)

    potency_loss = float(np.clip(art["reg_model"].predict(X_scaled)[0], 0.0, 100.0))
    spoil_prob = float(art["knn_model"].predict_proba(X_scaled)[0, 1])
    is_spoiled = int(art["knn_model"].predict(X_scaled)[0])

    status = "Spoiled" if is_spoiled == 1 else "Safe"
    advice = (
        "High spoilage risk — reroute or replace ice packs immediately."
        if is_spoiled == 1
        else "Cold-chain conditions look safe. Proceed with standard delivery."
    )

    return {
        "status": status,
        "potency_loss_pct": round(potency_loss, 1),
        "spoilage_prob": round(spoil_prob, 4),
        "mean_temp_c": mean_temp_c,
        "cumulative_degree_mins": cumulative_degree_mins,
        "advice": advice,
    }


if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=str(FRONTEND_DIST / "assets")), name="assets")

    @app.get("/{full_path:path}")
    def serve_react_spa(full_path: str):
        target = FRONTEND_DIST / full_path
        if full_path and target.exists() and target.is_file():
            return FileResponse(target)
        return FileResponse(FRONTEND_DIST / "index.html")


if __name__ == "__main__":
    uvicorn.run("api:app", host="127.0.0.1", port=8000, reload=False)
