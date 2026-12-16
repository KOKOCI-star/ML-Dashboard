"""
backend/main.py
Backend FastAPI untuk AgroControl ML Dashboard.
Menyediakan endpoint prediksi Classification, Clustering, Regression,
serta endpoint /metrics dan /datasets, dan menyajikan frontend statis.
"""

from __future__ import annotations

import json
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator

try:
    import joblib
except ImportError:
    joblib = None  # type: ignore[assignment]

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
FRONTEND_DIR = BASE_DIR / "frontend"

STATE: dict[str, Any] = {
    "classification": None,
    "clustering": None,
    "regression": None,
    "metrics": None,
    "datasets": None,
}


def load_artifacts() -> None:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    datasets_path = ARTIFACTS_DIR / "datasets_summary.json"

    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            STATE["metrics"] = json.load(f)

    if datasets_path.exists():
        with open(datasets_path, "r", encoding="utf-8") as f:
            STATE["datasets"] = json.load(f)

    if joblib is not None:
        cls_path = ARTIFACTS_DIR / "classification_model.joblib"
        clu_path = ARTIFACTS_DIR / "clustering_bundle.joblib"
        reg_path = ARTIFACTS_DIR / "regression_bundle.joblib"

        if cls_path.exists():
            STATE["classification"] = joblib.load(cls_path)
        if clu_path.exists():
            STATE["clustering"] = joblib.load(clu_path)
        if reg_path.exists():
            STATE["regression"] = joblib.load(reg_path)


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


load_artifacts()

app = FastAPI(
    title="AgroControl ML Dashboard API",
    description="API Machine Learning terintegrasi untuk Classification (Dry Bean), Clustering (Air Quality), dan Regression (UMKM).",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _check_finite(v: float) -> float:
    if not math.isfinite(v):
        raise ValueError("Nilai harus berupa angka valid (bukan NaN atau Infinity).")
    return float(v)


class ClassificationInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    Area: float = Field(..., gt=0)
    Perimeter: float = Field(..., gt=0)
    MajorAxisLength: float = Field(..., gt=0)
    MinorAxisLength: float = Field(..., gt=0)
    AspectRation: float = Field(..., gt=0)
    Eccentricity: float = Field(..., ge=0, le=1)
    ConvexArea: float = Field(..., gt=0)
    EquivDiameter: float = Field(..., gt=0)
    Extent: float = Field(..., gt=0, le=1)
    Solidity: float = Field(..., gt=0, le=1)
    roundness: float = Field(..., gt=0, le=1.5)
    Compactness: float = Field(..., gt=0, le=1.5)
    ShapeFactor1: float = Field(..., gt=0)
    ShapeFactor2: float = Field(..., gt=0)
    ShapeFactor3: float = Field(..., gt=0)
    ShapeFactor4: float = Field(..., gt=0, le=1.5)

    @field_validator("*")
    @classmethod
    def validate_finite(cls, v: float) -> float:
        return _check_finite(v)


class ClusteringInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    CO_GT: float = Field(..., alias="CO(GT)", ge=0)
    PT08_S1_CO: float = Field(..., alias="PT08.S1(CO)", ge=0)
    C6H6_GT: float = Field(..., alias="C6H6(GT)", ge=0)
    PT08_S2_NMHC: float = Field(..., alias="PT08.S2(NMHC)", ge=0)
    NOx_GT: float = Field(..., alias="NOx(GT)", ge=0)
    PT08_S3_NOx: float = Field(..., alias="PT08.S3(NOx)", ge=0)
    NO2_GT: float = Field(..., alias="NO2(GT)", ge=0)
    PT08_S4_NO2: float = Field(..., alias="PT08.S4(NO2)", ge=0)
    PT08_S5_O3: float = Field(..., alias="PT08.S5(O3)", ge=0)
    T: float = Field(..., ge=-50, le=80)
    RH: float = Field(..., ge=0, le=100)
    AH: float = Field(..., ge=0)

    @field_validator("*")
    @classmethod
    def validate_finite(cls, v: float) -> float:
        return _check_finite(v)


class RegressionInput(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    Net_Profit_Margin: float = Field(..., alias="Net_Profit_Margin (%)")
    Burn_Rate_Ratio: float = Field(..., ge=0)
    Transaction_Count: int = Field(..., ge=0)
    Avg_Historical_Rating: float = Field(..., ge=0, le=5)
    Review_Volatility: float = Field(..., ge=0)
    Business_Tenure_Months: int = Field(..., ge=0)
    Repeat_Order_Rate: float = Field(..., alias="Repeat_Order_Rate (%)", ge=0, le=100)
    Digital_Adoption_Score: float = Field(..., ge=0)
    Peak_Hour_Latency: Literal["Low", "Med", "High"]
    Location_Competitiveness: int = Field(..., ge=0)
    Sentiment_Score: float = Field(..., ge=-1, le=1)
    model_variant: Literal["filter", "baseline"] = "filter"


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "models_loaded": {
            "classification": STATE["classification"] is not None,
            "clustering": STATE["clustering"] is not None,
            "regression": STATE["regression"] is not None,
        },
        "metrics_loaded": STATE["metrics"] is not None,
        "datasets_loaded": STATE["datasets"] is not None,
    }


@app.get("/metrics")
@app.get("/api/metrics")
def get_metrics() -> dict[str, Any]:
    if STATE["metrics"] is None:
        raise HTTPException(
            status_code=503,
            detail="File metrics.json belum tersedia. Jalankan python train_models.py terlebih dahulu.",
        )
    return STATE["metrics"]


@app.get("/datasets")
@app.get("/api/datasets")
def get_datasets() -> dict[str, Any]:
    if STATE["datasets"] is None:
        raise HTTPException(
            status_code=503,
            detail="File datasets_summary.json belum tersedia. Jalankan python train_models.py terlebih dahulu.",
        )
    return STATE["datasets"]


@app.post("/predict/classification")
def predict_classification(payload: ClassificationInput) -> dict[str, Any]:
    bundle = STATE["classification"]
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Model Classification belum dimuat. Jalankan python train_models.py terlebih dahulu.",
        )

    try:
        feature_names: list[str] = bundle["feature_names"]
        model = bundle["model"]
        row = {name: getattr(payload, name) for name in feature_names}
        X_df = pd.DataFrame([row], columns=feature_names)

        pred = str(model.predict(X_df)[0])
        probs_raw = model.predict_proba(X_df)[0]
        probabilities = {
            str(cls): round(float(p), 4)
            for cls, p in zip(model.classes_, probs_raw)
        }

        return {
            "predicted_class": pred,
            "confidence": round(float(max(probs_raw)), 4),
            "probabilities": probabilities,
            "model_info": "DecisionTreeClassifier (Original Scenario, 16 fitur)",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal melakukan prediksi klasifikasi: {exc}") from exc


@app.post("/predict/clustering")
def predict_clustering(payload: ClusteringInput) -> dict[str, Any]:
    bundle = STATE["clustering"]
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Model Clustering belum dimuat. Jalankan python train_models.py terlebih dahulu.",
        )

    try:
        features: list[str] = bundle["features"]
        scaler = bundle["scaler"]
        kmeans = bundle["kmeans"]
        pca = bundle["pca"]
        label_map: dict[int, str] = bundle["label_map"]
        english_map: dict[str, str] = bundle["english_map"]

        raw_dict = payload.model_dump(by_alias=True)
        X_df = pd.DataFrame([[raw_dict[col] for col in features]], columns=features)

        X_scaled = scaler.transform(X_df)
        cluster_id = int(kmeans.predict(X_scaled)[0])
        category = label_map[cluster_id]
        category_en = english_map.get(category, category)

        pca_coords = pca.transform(X_scaled)[0]

        interpretations = {
            "Polusi Rendah": "Konsentrasi CO, Benzena (C6H6), dan NOx relatif rendah. Kondisi kualitas udara tergolong baik.",
            "Polusi Sedang": "Konsentrasi polutan berada pada tingkat menengah dengan suhu rata-rata lebih hangat. Perlu pemantauan berkala.",
            "Polusi Tinggi": "Konsentrasi CO, Benzena (C6H6), NOx, dan NO2 tinggi. Berisiko bagi kelompok sensitif dan perlu mitigasi.",
        }

        return {
            "cluster_id": cluster_id,
            "category": category,
            "category_en": category_en,
            "interpretation": interpretations.get(category, ""),
            "pca_point": {
                "x": round(float(pca_coords[0]), 4),
                "y": round(float(pca_coords[1]), 4),
            },
            "model_info": "KMeans (k=3, StandardScaler, 12 fitur sensor & cuaca)",
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal melakukan prediksi clustering: {exc}") from exc


@app.post("/predict/regression")
def predict_regression(payload: RegressionInput) -> dict[str, Any]:
    bundle = STATE["regression"]
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail="Model Regression belum dimuat. Jalankan python train_models.py terlebih dahulu.",
        )

    try:
        encoded_columns: list[str] = bundle["encoded_columns"]
        filter_features: list[str] = bundle["filter_features"]

        # Bangun baris fitur mentah lalu lakukan encoding identik dengan training
        row_encoded = {
            "Net_Profit_Margin (%)": float(payload.Net_Profit_Margin),
            "Burn_Rate_Ratio": float(payload.Burn_Rate_Ratio),
            "Transaction_Count": int(payload.Transaction_Count),
            "Avg_Historical_Rating": float(payload.Avg_Historical_Rating),
            "Review_Volatility": float(payload.Review_Volatility),
            "Business_Tenure_Months": int(payload.Business_Tenure_Months),
            "Repeat_Order_Rate (%)": float(payload.Repeat_Order_Rate),
            "Digital_Adoption_Score": float(payload.Digital_Adoption_Score),
            "Location_Competitiveness": int(payload.Location_Competitiveness),
            "Sentiment_Score": float(payload.Sentiment_Score),
            "Peak_Hour_Latency_Low": 1 if payload.Peak_Hour_Latency == "Low" else 0,
            "Peak_Hour_Latency_Med": 1 if payload.Peak_Hour_Latency == "Med" else 0,
        }

        if payload.model_variant == "baseline":
            model = bundle["baseline_model"]
            used_cols = encoded_columns
            model_name = "DecisionTreeRegressor Baseline (max_depth=5, 12 fitur)"
        else:
            model = bundle["filter_model"]
            used_cols = filter_features
            model_name = "DecisionTreeRegressor Filter Method (max_depth=5, 5 fitur terbaik)"

        X_df = pd.DataFrame([[row_encoded[c] for c in used_cols]], columns=used_cols)
        pred_revenue = float(model.predict(X_df)[0])

        return {
            "predicted_monthly_revenue": round(pred_revenue, 2),
            "model_used": model_name,
            "model_variant": payload.model_variant,
            "features_used": used_cols,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Gagal melakukan prediksi regresi: {exc}") from exc


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "index.html")

    @app.get("/styles.css")
    def serve_css() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "styles.css", media_type="text/css")

    @app.get("/app.js")
    def serve_js() -> FileResponse:
        return FileResponse(FRONTEND_DIR / "app.js", media_type="application/javascript")
