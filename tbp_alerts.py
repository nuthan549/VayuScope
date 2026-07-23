"""Shared alert system utilities for TBP runtime components."""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd


THRESHOLDS: Dict[str, Dict[str, float]] = {
    "O3": {
        "good": 60.0,
        "moderate": 100.0,
        "unhealthy_sensitive": 150.0,
        "unhealthy": 200.0,
    },
    "NO2": {
        "good": 40.0,
        "moderate": 80.0,
        "unhealthy_sensitive": 120.0,
        "unhealthy": 200.0,
    },
}

SEVERITY_ORDER = [
    "GOOD",
    "MODERATE",
    "UNHEALTHY_SENSITIVE",
    "UNHEALTHY",
    "HAZARDOUS",
]


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_datetime(value: object) -> datetime:
    if isinstance(value, datetime):
        return value
    return pd.to_datetime(value).to_pydatetime()


def classify_pollution_level(value: float, pollutant: str) -> Dict[str, str]:
    pollutant = pollutant.upper()
    if pollutant not in THRESHOLDS:
        raise ValueError(f"Unsupported pollutant: {pollutant}")

    v = _safe_float(value, 0.0)
    t = THRESHOLDS[pollutant]

    if v <= t["good"]:
        return {
            "severity": "GOOD",
            "category": "Good",
            "color": "green",
            "health_message": "Air quality is satisfactory.",
        }
    if v <= t["moderate"]:
        return {
            "severity": "MODERATE",
            "category": "Moderate",
            "color": "yellow",
            "health_message": "Acceptable for most people; sensitive individuals should monitor symptoms.",
        }
    if v <= t["unhealthy_sensitive"]:
        return {
            "severity": "UNHEALTHY_SENSITIVE",
            "category": "Unhealthy for Sensitive Groups",
            "color": "orange",
            "health_message": "Sensitive groups should reduce prolonged outdoor exposure.",
        }
    if v <= t["unhealthy"]:
        return {
            "severity": "UNHEALTHY",
            "category": "Unhealthy",
            "color": "red",
            "health_message": "Everyone should reduce outdoor activity and avoid strenuous exercise.",
        }
    return {
        "severity": "HAZARDOUS",
        "category": "Hazardous",
        "color": "purple",
        "health_message": "Health emergency conditions. Avoid outdoor exposure.",
    }


def generate_alert_record(
    site_id: int,
    prediction_datetime: object,
    pollutant: str,
    value: float,
    site_name: Optional[str] = None,
    site_type: Optional[str] = None,
) -> Dict[str, object]:
    pollutant = pollutant.upper()
    dt = _as_datetime(prediction_datetime)
    level = classify_pollution_level(value, pollutant)
    threshold_exceeded = level["severity"] not in {"GOOD", "MODERATE"}
    dt_key = dt.strftime("%Y-%m-%d_%H-%M-%S")

    return {
        "alert_id": f"{site_id}_{pollutant}_{dt_key}",
        "timestamp": datetime.utcnow().isoformat(),
        "prediction_datetime": dt.strftime("%Y-%m-%d %H:%M:%S"),
        "site_id": int(site_id),
        "site_name": site_name or f"Site {site_id}",
        "site_type": site_type or "Unknown",
        "pollutant": pollutant,
        "value": round(_safe_float(value), 4),
        "severity": level["severity"],
        "category": level["category"],
        "health_message": level["health_message"],
        "message": (
            f"{level['category']} - {pollutant} at {site_name or f'Site {site_id}'} "
            f"is {round(_safe_float(value), 2)} ug/m3."
        ),
        "threshold_exceeded": threshold_exceeded,
    }


def evaluate_prediction(
    site_id: int,
    prediction_datetime: object,
    o3_value: float,
    no2_value: float,
    site_name: Optional[str] = None,
    site_type: Optional[str] = None,
) -> Dict[str, object]:
    o3_alert = generate_alert_record(site_id, prediction_datetime, "O3", o3_value, site_name, site_type)
    no2_alert = generate_alert_record(site_id, prediction_datetime, "NO2", no2_value, site_name, site_type)
    all_alerts = [o3_alert, no2_alert]
    active_alerts = [a for a in all_alerts if bool(a.get("threshold_exceeded"))]
    return {
        "o3": o3_alert,
        "no2": no2_alert,
        "active_alerts": active_alerts,
    }


def _ensure_parent_dir(path: str) -> None:
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)


def _load_history_df(alert_log_path: str) -> pd.DataFrame:
    if not os.path.exists(alert_log_path):
        return pd.DataFrame()
    return pd.read_csv(alert_log_path)


def _severity_rank(series: pd.Series) -> pd.Series:
    rank_map = {name: i for i, name in enumerate(SEVERITY_ORDER)}
    return series.map(rank_map).fillna(-1).astype(int)


def persist_alerts(alerts: Iterable[Dict[str, object]], alert_log_path: str) -> int:
    alerts_list = list(alerts)
    if not alerts_list:
        return 0

    _ensure_parent_dir(alert_log_path)
    new_df = pd.DataFrame(alerts_list)
    if new_df.empty:
        return 0

    if os.path.exists(alert_log_path):
        existing_df = pd.read_csv(alert_log_path)
        merged = pd.concat([existing_df, new_df], ignore_index=True)
        if "alert_id" in merged.columns:
            merged = merged.drop_duplicates(subset=["alert_id"], keep="last")
    else:
        merged = new_df

    merged.to_csv(alert_log_path, index=False)
    return len(new_df)


def refresh_current_alerts(
    alert_log_path: str,
    current_alerts_path: str,
    window_hours: int = 24,
    reference_time: Optional[datetime] = None,
) -> List[Dict[str, object]]:
    _ensure_parent_dir(current_alerts_path)
    if not os.path.exists(alert_log_path):
        with open(current_alerts_path, "w", encoding="utf-8") as f:
            json.dump([], f, indent=2)
        return []

    history = _load_history_df(alert_log_path)
    if history.empty:
        with open(current_alerts_path, "w", encoding="utf-8") as f:
            json.dump([], f, indent=2)
        return []

    if "prediction_datetime" not in history.columns:
        raise ValueError("alert_log.csv is missing 'prediction_datetime' column")

    history["pred_dt"] = pd.to_datetime(history["prediction_datetime"], errors="coerce")
    history = history.dropna(subset=["pred_dt"])
    if history.empty:
        with open(current_alerts_path, "w", encoding="utf-8") as f:
            json.dump([], f, indent=2)
        return []

    if reference_time is not None:
        now = reference_time
    else:
        latest_pred = history["pred_dt"].max()
        real_now = datetime.utcnow()
        if pd.isna(latest_pred):
            now = real_now
        else:
            latest_dt = latest_pred.to_pydatetime()
            # For static/historical prediction files, derive "current window" from latest prediction.
            now = latest_dt if latest_dt < (real_now - timedelta(hours=48)) else real_now
    window_start = now - timedelta(hours=max(1, int(window_hours)))
    current = history[history["pred_dt"] >= window_start].copy()
    if "threshold_exceeded" in current.columns:
        current = current[current["threshold_exceeded"].astype(str).str.lower() == "true"]

    if current.empty:
        with open(current_alerts_path, "w", encoding="utf-8") as f:
            json.dump([], f, indent=2)
        return []

    current["_sev_rank"] = _severity_rank(current["severity"])
    current = current.sort_values(by=["_sev_rank", "pred_dt"], ascending=[False, False])
    current = current.drop(columns=["_sev_rank", "pred_dt"])
    records = current.to_dict("records")

    with open(current_alerts_path, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)

    return records


def get_current_alerts(current_alerts_path: str) -> List[Dict[str, object]]:
    if not os.path.exists(current_alerts_path):
        return []
    with open(current_alerts_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def get_alert_history(alert_log_path: str, limit: Optional[int] = None) -> List[Dict[str, object]]:
    if not os.path.exists(alert_log_path):
        return []
    df = pd.read_csv(alert_log_path)
    if "prediction_datetime" in df.columns:
        df["pred_dt"] = pd.to_datetime(df["prediction_datetime"], errors="coerce")
        df = df.sort_values("pred_dt", ascending=False).drop(columns=["pred_dt"])
    if limit is not None and limit > 0:
        df = df.head(limit)
    return df.to_dict("records")


def generate_alerts_from_predictions(
    predictions_df: pd.DataFrame,
    site_lookup: Dict[int, Dict[str, object]],
    datetime_column: str = "datetime",
    o3_column: str = "O3_pred",
    no2_column: str = "NO2_pred",
    site_column: str = "site",
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    required = {datetime_column, o3_column, no2_column, site_column}
    missing = required.difference(predictions_df.columns)
    if missing:
        raise ValueError(f"Predictions data is missing required columns: {sorted(missing)}")

    alerts: List[Dict[str, object]] = []
    active: List[Dict[str, object]] = []
    for _, row in predictions_df.iterrows():
        site_id = int(row[site_column])
        site_meta = site_lookup.get(site_id, {})
        result = evaluate_prediction(
            site_id=site_id,
            prediction_datetime=row[datetime_column],
            o3_value=_safe_float(row[o3_column]),
            no2_value=_safe_float(row[no2_column]),
            site_name=str(site_meta.get("name", f"Site {site_id}")),
            site_type=str(site_meta.get("type", "Unknown")),
        )
        alerts.extend([result["o3"], result["no2"]])
        active.extend(result["active_alerts"])

    return alerts, active
