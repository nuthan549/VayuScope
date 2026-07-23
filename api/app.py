"""TBP Air Quality Forecasting API

Real-time prediction API for O3 and NO2 pollution levels.
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Any, Dict, List, Optional
import joblib
import pandas as pd
import json
from datetime import datetime
import os
import sys

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from tbp_alerts import (
    THRESHOLDS,
    evaluate_prediction,
    get_alert_history,
    get_current_alerts,
    persist_alerts,
    refresh_current_alerts,
)

# Initialize FastAPI
app = FastAPI(
    title="TBP Air Quality Forecasting API",
    description="Real-time O3 and NO2 predictions using advanced ML models",
    version="1.0.0"
)

# Enable CORS (allow web apps to access API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify allowed domains
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load models at startup
MODELS_DIR = os.path.join(BASE_DIR, "models")
METADATA_DIR = os.path.join(BASE_DIR, "metadata")
ALERTS_DIR = os.path.join(BASE_DIR, "alerts")
ALERT_LOG_PATH = os.path.join(ALERTS_DIR, "alert_log.csv")
CURRENT_ALERTS_PATH = os.path.join(ALERTS_DIR, "current_alerts.json")

try:
    o3_model = joblib.load(os.path.join(MODELS_DIR, "o3_model_v2.pkl"))
    no2_model = joblib.load(os.path.join(MODELS_DIR, "no2_model_v2.pkl"))

    with open(os.path.join(METADATA_DIR, "model_metadata_v2.json"), "r") as f:
        model_metadata = json.load(f)

    MODELS_LOADED = True
    print("Models loaded successfully")
except Exception as e:
    MODELS_LOADED = False
    print(f"Warning: Models not loaded: {e}")

# Site information
SITES = {
    1: {"name": "Site 1", "lat": 28.69536, "lon": 77.18168, "type": "urban_commercial"},
    2: {"name": "Site 2", "lat": 28.57180, "lon": 77.07125, "type": "suburban_residential"},
    3: {"name": "Site 3", "lat": 28.58278, "lon": 77.23441, "type": "urban_mixed"},
    4: {"name": "Site 4", "lat": 28.82286, "lon": 77.10197, "type": "suburban_industrial"},
    5: {"name": "Site 5", "lat": 28.53077, "lon": 77.27123, "type": "urban_residential"},
    6: {"name": "Site 6", "lat": 28.72954, "lon": 77.09601, "type": "suburban_mixed"},
    7: {"name": "Site 7", "lat": 28.71052, "lon": 77.24951, "type": "urban_commercial"}
}

# Pydantic models for request/response validation
class PredictionRequest(BaseModel):
    site: int = Field(..., ge=1, le=7, description="Site ID (1-7)")
    datetime: str = Field(..., description="Datetime in format: YYYY-MM-DD HH:00:00")
    O3_forecast: float = Field(..., description="O3 forecast value")
    NO2_forecast: float = Field(..., description="NO2 forecast value")
    T_forecast: float = Field(..., description="Temperature forecast (K)")
    q_forecast: float = Field(..., description="Humidity forecast (kg/kg)")
    u_forecast: float = Field(..., description="Wind u-component (m/s)")
    v_forecast: float = Field(..., description="Wind v-component (m/s)")
    w_forecast: float = Field(..., description="Wind w-component (m/s)")
    NO2_satellite: Optional[float] = Field(None, description="NO2 satellite data")
    HCHO_satellite: Optional[float] = Field(None, description="HCHO satellite data")
    ratio_satellite: Optional[float] = Field(None, description="Ratio satellite data")

class PredictionResponse(BaseModel):
    site: int
    datetime: str
    O3_prediction: float
    NO2_prediction: float
    confidence: str
    model_version: str
    o3_severity: str
    no2_severity: str
    active_alerts: int
    alerts: List[Dict[str, Any]]

class BatchPredictionRequest(BaseModel):
    predictions: List[PredictionRequest]


class AlertEvaluationRequest(BaseModel):
    site: int = Field(..., ge=1, le=7, description="Site ID (1-7)")
    datetime: str = Field(..., description="Datetime in format: YYYY-MM-DD HH:00:00")
    O3_prediction: float = Field(..., description="Predicted O3 value")
    NO2_prediction: float = Field(..., description="Predicted NO2 value")
    persist: bool = Field(True, description="Persist active alerts to files")

# API Endpoints
@app.get("/")
async def root():
    """API information"""
    return {
        "name": "TBP Air Quality Forecasting API",
        "version": "1.0.0",
        "status": "operational" if MODELS_LOADED else "models not loaded",
        "endpoints": [
            "/health",
            "/predict",
            "/predict_batch",
            "/models/info",
            "/sites",
            "/alerts/config",
            "/alerts/current",
            "/alerts/history",
            "/alerts/evaluate",
        ],
        "docs": "/docs"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if MODELS_LOADED else "unhealthy",
        "models_loaded": MODELS_LOADED,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/sites")
async def get_sites():
    """Get available monitoring sites"""
    return SITES

@app.get("/models/info")
async def get_model_info():
    """Get model metadata"""
    if not MODELS_LOADED:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return model_metadata

@app.post("/predict", response_model=PredictionResponse)
async def predict(request: PredictionRequest):
    """Make a single prediction"""
    if not MODELS_LOADED:
        raise HTTPException(status_code=503, detail="Models not loaded")

    try:
        # Parse datetime
        dt = pd.to_datetime(request.datetime)

        # Create feature dictionary (simplified - in production would need full preprocessing)
        features = {
            "year": dt.year,
            "month": dt.month,
            "day": dt.day,
            "hour": dt.hour,
            "dayofweek": dt.dayofweek,
            "is_weekend": 1 if dt.dayofweek >= 5 else 0,
            "site": request.site,
            "O3_forecast": request.O3_forecast,
            "NO2_forecast": request.NO2_forecast,
            "T_forecast": request.T_forecast,
            "q_forecast": request.q_forecast,
            "u_forecast": request.u_forecast,
            "v_forecast": request.v_forecast,
            "w_forecast": request.w_forecast,
            "NO2_satellite": request.NO2_satellite or 0,
            "HCHO_satellite": request.HCHO_satellite or 0,
            "ratio_satellite": request.ratio_satellite or 0,
            "Latitude N": SITES[request.site]["lat"],
            "Longitude E": SITES[request.site]["lon"]
        }

        # Add dummy lag features (in production, would use historical data)
        for i in range(1, 8):
            features[f"lag_{i}_O3"] = 0
            features[f"lag_{i}_NO2"] = 0

        # Add satellite age features
        features["NO2_satellite_age_hours"] = 0
        features["HCHO_satellite_age_hours"] = 0
        features["ratio_satellite_age_hours"] = 0

        # Convert to DataFrame
        X = pd.DataFrame([features])

        # Ensure feature order matches training
        expected_features = model_metadata.get("features", [])
        if expected_features:
            # Reorder and fill missing
            for feat in expected_features:
                if feat not in X.columns:
                    X[feat] = 0
            X = X[expected_features]

        # Make predictions
        o3_pred = float(o3_model.predict(X)[0])
        no2_pred = float(no2_model.predict(X)[0])

        # Determine confidence (simplified)
        confidence = "high" if (o3_pred > 0 and no2_pred > 0) else "low"

        site_meta = SITES.get(request.site, {})
        alert_result = evaluate_prediction(
            site_id=request.site,
            prediction_datetime=request.datetime,
            o3_value=o3_pred,
            no2_value=no2_pred,
            site_name=site_meta.get("name"),
            site_type=site_meta.get("type"),
        )
        active_alerts = alert_result["active_alerts"]
        if active_alerts:
            persist_alerts(active_alerts, ALERT_LOG_PATH)
        refresh_current_alerts(ALERT_LOG_PATH, CURRENT_ALERTS_PATH)

        return PredictionResponse(
            site=request.site,
            datetime=request.datetime,
            O3_prediction=round(o3_pred, 2),
            NO2_prediction=round(no2_pred, 2),
            confidence=confidence,
            model_version=model_metadata.get("model_version", "unknown"),
            o3_severity=alert_result["o3"]["severity"],
            no2_severity=alert_result["no2"]["severity"],
            active_alerts=len(active_alerts),
            alerts=[alert_result["o3"], alert_result["no2"]],
        )

    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Prediction error: {str(e)}")

@app.post("/predict_batch")
async def predict_batch(request: BatchPredictionRequest):
    """Make batch predictions"""
    if not MODELS_LOADED:
        raise HTTPException(status_code=503, detail="Models not loaded")

    results = []
    for pred_request in request.predictions:
        try:
            result = await predict(pred_request)
            results.append(result)
        except Exception as e:
            results.append({"error": str(e), "request": pred_request.dict()})

    return {"predictions": results, "count": len(results)}


@app.get("/alerts/config")
async def get_alert_config():
    """Get pollutant thresholds used for alerting."""
    return {"thresholds": THRESHOLDS}


@app.get("/alerts/current")
async def get_active_alerts():
    """Get currently active alerts."""
    refresh_current_alerts(ALERT_LOG_PATH, CURRENT_ALERTS_PATH)
    alerts = get_current_alerts(CURRENT_ALERTS_PATH)
    return {"alerts": alerts, "count": len(alerts)}


@app.get("/alerts/history")
async def get_alerts_history(limit: int = Query(100, ge=1, le=2000)):
    """Get historical alerts from CSV log."""
    alerts = get_alert_history(ALERT_LOG_PATH, limit=limit)
    return {"alerts": alerts, "count": len(alerts)}


@app.post("/alerts/evaluate")
async def evaluate_alerts(request: AlertEvaluationRequest):
    """Evaluate a prediction for alerting and optionally persist active alerts."""
    site_meta = SITES.get(request.site, {})
    result = evaluate_prediction(
        site_id=request.site,
        prediction_datetime=request.datetime,
        o3_value=request.O3_prediction,
        no2_value=request.NO2_prediction,
        site_name=site_meta.get("name"),
        site_type=site_meta.get("type"),
    )

    if request.persist and result["active_alerts"]:
        persist_alerts(result["active_alerts"], ALERT_LOG_PATH)
        refresh_current_alerts(ALERT_LOG_PATH, CURRENT_ALERTS_PATH)

    return {
        "site": request.site,
        "datetime": request.datetime,
        "o3": result["o3"],
        "no2": result["no2"],
        "active_alerts": result["active_alerts"],
        "active_count": len(result["active_alerts"]),
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
