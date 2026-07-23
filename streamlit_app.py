import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from tbp_alerts import (
    THRESHOLDS,
    evaluate_prediction,
    generate_alerts_from_predictions,
    get_current_alerts,
    persist_alerts,
    refresh_current_alerts,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
METADATA_DIR = os.path.join(BASE_DIR, "metadata")
PROCESSED_DIR = os.path.join(BASE_DIR, "processed")
ALERTS_DIR = os.path.join(BASE_DIR, "alerts")
VIS_READY_DIR = os.path.join(BASE_DIR, "visualization_ready")
SPATIAL_HEATMAPS_DIR = os.path.join(BASE_DIR, "spatial_analysis", "heatmaps")

O3_MODEL_PATH = os.path.join(MODELS_DIR, "o3_model_v2.pkl")
NO2_MODEL_PATH = os.path.join(MODELS_DIR, "no2_model_v2.pkl")
NO2_BLEND_BUNDLE_PATH = os.path.join(MODELS_DIR, "no2_blend_bundle_v2.pkl")
XGB_METADATA_PATH = os.path.join(METADATA_DIR, "model_metadata_v2.json")
GNN_METADATA_PATH = os.path.join(METADATA_DIR, "gnn_transformer_metadata.json")


st.set_page_config(
    page_title="VayuScope",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
<style>
    .main-header {font-size: 48px; color: #eaf2ff; text-align: center; font-weight: 800;}
    .sub-header {font-size: 24px; color: #c7d2fe; text-align: center; font-weight: 600;}
    .metric-card {
        background-color: #101826;
        border: 1px solid #334155;
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .metric-card h2 {color: #e5e7eb !important; margin-bottom: 12px;}
    .metric-card h1 {margin-top: 0;}
    .alert-critical {background-color: #e74c3c; color: white; padding: 15px; border-radius: 5px;}
    .alert-moderate {background-color: #f39c12; color: white; padding: 15px; border-radius: 5px;}
    .alert-good {background-color: #27ae60; color: white; padding: 15px; border-radius: 5px;}
    .stApp, .stApp p, .stApp span, .stApp label, .stApp li, .stApp div {
        color: #e5e7eb;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4 {
        color: #f8fafc;
    }
    .stMarkdown a {color: #93c5fd !important;}
    [data-testid="stSidebar"] .main-header {color: #dbeafe !important;}
    [data-testid="stSidebar"] .sub-header {color: #bfdbfe !important;}
    .stSelectbox label, .stNumberInput label, .stDateInput label, .stSlider label, .stRadio label, .stTextInput label {
        color: #f1f5f9 !important;
        font-weight: 600;
    }
    .stCaption {color: #cbd5e1 !important;}
    [data-testid="stMetricLabel"] {color: #cbd5e1 !important;}
    [data-testid="stMetricValue"] {color: #f8fafc !important;}
    .stDataFrame thead th {color: #f8fafc !important;}
</style>
""",
    unsafe_allow_html=True,
)


SITES = {
    1: {"name": "RK Puram", "type": "Urban Residential", "lat": 28.5631, "lon": 77.1725},
    2: {"name": "Mandir Marg", "type": "Urban Traffic", "lat": 28.6369, "lon": 77.2007},
    3: {"name": "ITO", "type": "Urban Traffic", "lat": 28.6289, "lon": 77.2496},
    4: {"name": "North Campus", "type": "Urban Residential", "lat": 28.6877, "lon": 77.2064},
    5: {"name": "Vivek Vihar", "type": "Residential", "lat": 28.6724, "lon": 77.3156},
    6: {"name": "Dwarka", "type": "Suburban", "lat": 28.5921, "lon": 77.0460},
    7: {"name": "Vasundhara", "type": "Industrial", "lat": 28.6602, "lon": 77.3662},
}


def _read_json(path):
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _extract_metric_block(obj):
    if not isinstance(obj, dict):
        return {}
    if {"r2", "rmse", "mae"}.issubset(set(obj.keys())):
        return obj
    if isinstance(obj.get("test"), dict):
        return obj["test"]
    if isinstance(obj.get("metrics"), dict):
        return obj["metrics"]
    return {}


def _extract_r2(meta, keys):
    cur = meta
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return None
        cur = cur[k]
    if isinstance(cur, (int, float)):
        return float(cur)
    return None


def _list_files(folder, exts):
    if not os.path.isdir(folder):
        return []
    out = []
    for f in sorted(os.listdir(folder)):
        fp = os.path.join(folder, f)
        if os.path.isfile(fp) and any(f.lower().endswith(ext) for ext in exts):
            out.append(fp)
    return out


def _render_html_file(path, height=750):
    try:
        with open(path, "r", encoding="utf-8") as f:
            html = f.read()
        # Prevent in-frame relative-link navigation from breaking Streamlit routing.
        html = (
            "<style>a{pointer-events:none!important;cursor:default!important;text-decoration:none!important;}</style>"
            + html
        )
        components.html(html, height=height, scrolling=True)
    except Exception as e:
        st.error(f"Could not render HTML file: {e}")


def _render_png_file(path):
    try:
        if not os.path.exists(path):
            st.error(f"PNG not found: {path}")
            return
        with open(path, "rb") as f:
            img_bytes = f.read()
        if not img_bytes:
            st.error(f"PNG is empty: {path}")
            return
        st.image(img_bytes, caption=os.path.basename(path), use_column_width=True)
    except Exception as e:
        st.error(f"Could not render PNG file: {e}")


def _alert_css_class(severity):
    severity = str(severity or "").upper()
    if severity == "GOOD":
        return "alert-good"
    if severity == "MODERATE":
        return "alert-moderate"
    return "alert-critical"


def _alert_message(alert):
    if isinstance(alert, dict) and alert.get("message"):
        return str(alert["message"])
    pollutant = str(alert.get("pollutant", "Pollutant"))
    value = alert.get("value")
    site_name = str(alert.get("site_name", f"Site {alert.get('site_id', '')}")).strip()
    category = str(alert.get("category", "Alert"))
    health_message = str(alert.get("health_message", "")).strip()
    value_text = f"{float(value):.2f} μg/m³" if value is not None else "N/A"
    base = f"{category} - {pollutant} at {site_name}: {value_text}."
    return f"{base} {health_message}".strip()


@st.cache_resource
def load_models():
    model_info = {
        "o3_model": None,
        "no2_model": None,
        "no2_raw_model": None,
        "no2_log_model": None,
        "no2_blend_alpha_raw": None,
        "no2_blend_alpha_log": None,
        "feature_columns": None,
        "loaded": False,
        "error": None,
    }
    try:
        model_info["o3_model"] = joblib.load(O3_MODEL_PATH)
        model_info["no2_model"] = joblib.load(NO2_MODEL_PATH)
        if os.path.exists(NO2_BLEND_BUNDLE_PATH):
            bundle = joblib.load(NO2_BLEND_BUNDLE_PATH)
            model_info["no2_raw_model"] = bundle.get("model_no2_raw")
            model_info["no2_log_model"] = bundle.get("model_no2_log")
            model_info["no2_blend_alpha_raw"] = bundle.get("no2_blend_alpha_raw")
            model_info["no2_blend_alpha_log"] = bundle.get("no2_blend_alpha_log")
            model_info["feature_columns"] = bundle.get("feature_columns")
        if model_info["feature_columns"] is None:
            meta = _read_json(XGB_METADATA_PATH) or {}
            model_info["feature_columns"] = meta.get("feature_columns")
        model_info["loaded"] = True
    except Exception as e:
        model_info["error"] = str(e)
    return model_info


@st.cache_data
def load_historical_data():
    for p in [
        os.path.join(PROCESSED_DIR, "train_preprocessed.pkl"),
        os.path.join(PROCESSED_DIR, "train_with_traffic.pkl"),
    ]:
        if os.path.exists(p):
            try:
                return pd.read_pickle(p)
            except Exception:
                continue
    return pd.DataFrame()


def build_prediction_features(site_id, pred_date, pred_hour, o3_forecast, no2_forecast, temp, humidity):
    dt = pd.Timestamp(datetime.combine(pred_date, datetime.min.time())).replace(hour=int(pred_hour))
    base = {
        "site": float(site_id),
        "year": float(dt.year),
        "month": float(dt.month),
        "day": float(dt.day),
        "hour": float(dt.hour),
        "dayofweek": float(dt.dayofweek),
        "day_of_week": float(dt.dayofweek),
        "is_weekend": float(1 if dt.dayofweek >= 5 else 0),
        "O3_forecast": float(o3_forecast),
        "NO2_forecast": float(no2_forecast),
        "T_forecast": float(temp),
        "q_forecast": float(humidity),
        "u_forecast": 2.5,
        "v_forecast": 1.8,
        "w_forecast": 0.1,
        "wind_speed": float(np.sqrt(2.5 ** 2 + 1.8 ** 2)),
        "hour_sin": float(np.sin(2 * np.pi * dt.hour / 24)),
        "hour_cos": float(np.cos(2 * np.pi * dt.hour / 24)),
        "month_sin": float(np.sin(2 * np.pi * dt.month / 12)),
        "month_cos": float(np.cos(2 * np.pi * dt.month / 12)),
        "dow_sin": float(np.sin(2 * np.pi * dt.dayofweek / 7)),
        "dow_cos": float(np.cos(2 * np.pi * dt.dayofweek / 7)),
        "O3_lag1": float(o3_forecast * 0.95),
        "NO2_lag1": float(no2_forecast * 0.92),
        "temp_humidity_interaction": float(temp * humidity),
    }
    row = pd.DataFrame([base])
    row[f"site_{site_id}"] = 1.0
    return row


def align_to_model_features(df_row, feature_cols):
    out = df_row.copy()
    for c in feature_cols:
        if c not in out.columns:
            out[c] = 0.0
    out = out[feature_cols]
    out = out.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out.astype(np.float32)


def _extract_model_features(model):
    # Prefer exact XGBoost feature names from fitted booster
    try:
        booster = model.get_booster()
        names = booster.feature_names
        if names and len(names) > 0:
            return list(names)
    except Exception:
        pass
    return None


def _prepare_input_for_model(df_row, model, fallback_features=None):
    model_features = _extract_model_features(model)
    if not model_features:
        model_features = fallback_features
    if model_features:
        return align_to_model_features(df_row, model_features)
    # Last fallback: numeric only
    out = df_row.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    numeric_cols = out.select_dtypes(include=[np.number]).columns.tolist()
    return out[numeric_cols].astype(np.float32)


st.sidebar.markdown('<p class="main-header">🌍 VayuScope</p>', unsafe_allow_html=True)
st.sidebar.markdown('<p class="sub-header">Air Quality Forecasting</p>', unsafe_allow_html=True)
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigate",
    ["🏠 Home", "🔮 Real-time Predictions", "📊 Historical Analysis", "⚖️ Model Comparison", "🚨 Alert Monitor", "📈 Statistics"],
)

model_info = load_models()
models_loaded = model_info["loaded"]

if model_info["error"]:
    st.error(f"Model loading error: {model_info['error']}")


if page == "🏠 Home":
    st.markdown('<p class="main-header">VayuScope</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Delhi NCR Pollution Prediction Platform</p>', unsafe_allow_html=True)
    st.markdown("---")

    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Monitoring Sites", "7", "Across Delhi NCR")
    with c2:
        st.metric("Pollutants", "2", "O3 & NO2")
    with c3:
        st.metric("Model Status", "✅ Active" if models_loaded else "❌ Error")

    st.markdown("### 📍 Monitoring Sites")
    sites_df = pd.DataFrame(
        [{"Site ID": k, "Location": v["name"], "Type": v["type"], "Latitude": v["lat"], "Longitude": v["lon"]} for k, v in SITES.items()]
    )
    st.dataframe(sites_df, use_container_width=True)

    st.markdown("### 🎯 System Capabilities")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
        **Core Features:**
        - Hourly O3 and NO2 predictions
        - XGBoost baseline models
        - Traffic data integration
        - Advanced feature engineering
        """
        )
    with c2:
        st.markdown(
            """
        **Advanced Features:**
        - GNN + Transformer models
        - Real-time API
        - Automated alert system
        - Spatial interpolation
        """
        )

elif page == "🔮 Real-time Predictions":
    st.markdown('<p class="main-header">Real-time Pollution Prediction</p>', unsafe_allow_html=True)

    if not models_loaded:
        st.error("❌ Models not loaded. Please check model files.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            site_id = st.selectbox("Select Site", options=list(SITES.keys()), format_func=lambda x: f"{x}: {SITES[x]['name']}")
            pred_date = st.date_input("Prediction Date", value=datetime.now().date())
            pred_hour = st.slider("Hour", 0, 23, 12)
        with c2:
            o3_forecast = st.number_input("O3 Forecast (μg/m³)", 0.0, 300.0, 45.0)
            no2_forecast = st.number_input("NO2 Forecast (μg/m³)", 0.0, 250.0, 38.0)
            temp = st.number_input("Temperature (K)", 273.0, 323.0, 303.5)
            humidity = st.number_input("Specific Humidity (kg/kg)", 0.001, 0.030, 0.012)

        if st.button("🔮 Predict", type="primary"):
            try:
                row = build_prediction_features(site_id, pred_date, pred_hour, o3_forecast, no2_forecast, temp, humidity)
                feature_cols = model_info.get("feature_columns")
                X_o3 = _prepare_input_for_model(row, model_info["o3_model"], feature_cols)
                o3_pred = float(model_info["o3_model"].predict(X_o3)[0])

                if (
                    model_info.get("no2_raw_model") is not None
                    and model_info.get("no2_log_model") is not None
                    and model_info.get("no2_blend_alpha_raw") is not None
                    and model_info.get("no2_blend_alpha_log") is not None
                ):
                    X_no2_raw = _prepare_input_for_model(row, model_info["no2_raw_model"], feature_cols)
                    X_no2_log = _prepare_input_for_model(row, model_info["no2_log_model"], feature_cols)
                    no2_raw = float(model_info["no2_raw_model"].predict(X_no2_raw)[0])
                    no2_log = float(np.expm1(model_info["no2_log_model"].predict(X_no2_log)[0]))
                    no2_pred = float(
                        model_info["no2_blend_alpha_raw"] * max(0.0, no2_raw)
                        + model_info["no2_blend_alpha_log"] * max(0.0, no2_log)
                    )
                else:
                    X_no2 = _prepare_input_for_model(row, model_info["no2_model"], feature_cols)
                    no2_pred = float(model_info["no2_model"].predict(X_no2)[0])

                o3_pred = max(0.0, o3_pred)
                no2_pred = max(0.0, no2_pred)
                st.success("✅ Prediction completed!")

                pred_dt = pd.Timestamp(datetime.combine(pred_date, datetime.min.time())).replace(hour=int(pred_hour))
                site_meta = SITES.get(site_id, {})
                # Conservative alerting: use worst-case between model prediction and provided forecast.
                alert_o3_value = max(float(o3_pred), float(o3_forecast))
                alert_no2_value = max(float(no2_pred), float(no2_forecast))
                alert_eval = evaluate_prediction(
                    site_id=site_id,
                    prediction_datetime=pred_dt,
                    o3_value=alert_o3_value,
                    no2_value=alert_no2_value,
                    site_name=site_meta.get("name"),
                    site_type=site_meta.get("type"),
                )
                active_alerts = alert_eval["active_alerts"]
                if active_alerts:
                    persist_alerts(active_alerts, os.path.join(ALERTS_DIR, "alert_log.csv"))
                refresh_current_alerts(
                    os.path.join(ALERTS_DIR, "alert_log.csv"),
                    os.path.join(ALERTS_DIR, "current_alerts.json"),
                )

                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(
                        f"""
                    <div class="metric-card">
                        <h2>O3 Prediction</h2>
                        <h1 style="color: #3498db;">{o3_pred:.2f} μg/m³</h1>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )
                with c2:
                    st.markdown(
                        f"""
                    <div class="metric-card">
                        <h2>NO2 Prediction</h2>
                        <h1 style="color: #e74c3c;">{no2_pred:.2f} μg/m³</h1>
                    </div>
                    """,
                        unsafe_allow_html=True,
                    )

                st.markdown("### Health Interpretation")
                o3_sev = alert_eval["o3"]["severity"]
                no2_sev = alert_eval["no2"]["severity"]
                o3_msg = alert_eval["o3"]["health_message"]
                no2_msg = alert_eval["no2"]["health_message"]
                st.markdown(
                    f'<div class="{_alert_css_class(o3_sev)}">O3: {o3_sev} '
                    f'(alert value: {alert_o3_value:.2f} μg/m³) - {o3_msg}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="{_alert_css_class(no2_sev)}">NO2: {no2_sev} '
                    f'(alert value: {alert_no2_value:.2f} μg/m³) - {no2_msg}</div>',
                    unsafe_allow_html=True,
                )

                st.markdown("### Alert Output")
                if active_alerts:
                    st.warning(
                        f"⚠️ {len(active_alerts)} active alert(s) saved to alerts/current_alerts.json and alerts/alert_log.csv"
                    )
                else:
                    st.success("✅ No active alerts. Prediction was logged as safe/moderate.")

            except Exception as e:
                st.error(f"Prediction error: {e}")
                st.info("Run notebooks 02b and 03 again to regenerate feature-compatible models and metadata.")

elif page == "📊 Historical Analysis":
    st.markdown('<p class="main-header">Historical Data Analysis</p>', unsafe_allow_html=True)
    df = load_historical_data()
    if df.empty:
        st.warning("No historical data found.")
    else:
        site_id = st.selectbox("Select Site", options=list(SITES.keys()), format_func=lambda x: f"{x}: {SITES[x]['name']}")
        site_df = df[df["site"] == site_id].copy()

        o3_col = "O3_target" if "O3_target" in site_df.columns else ("O3" if "O3" in site_df.columns else None)
        no2_col = "NO2_target" if "NO2_target" in site_df.columns else ("NO2" if "NO2" in site_df.columns else None)

        if len(site_df) > 0:
            st.markdown(f"### Data for {SITES[site_id]['name']}")
            st.markdown(f"**Total records:** {len(site_df):,}")

            if "datetime" in site_df.columns:
                site_df = site_df.sort_values("datetime")
                fig = go.Figure()
                if o3_col:
                    fig.add_trace(go.Scatter(x=site_df["datetime"], y=site_df[o3_col], name="O3", line=dict(color="blue")))
                if no2_col:
                    fig.add_trace(go.Scatter(x=site_df["datetime"], y=site_df[no2_col], name="NO2", line=dict(color="red")))
                fig.update_layout(
                    title="Pollution Levels Over Time",
                    xaxis_title="Time",
                    yaxis_title="Concentration (μg/m³)",
                    height=400,
                )
                st.plotly_chart(fig, use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                if o3_col:
                    st.markdown("#### O3 Statistics")
                    st.write(site_df[o3_col].describe())
            with c2:
                if no2_col:
                    st.markdown("#### NO2 Statistics")
                    st.write(site_df[no2_col].describe())

elif page == "⚖️ Model Comparison":
    st.markdown('<p class="main-header">Model Performance Comparison</p>', unsafe_allow_html=True)
    try:
        xgb_meta = _read_json(XGB_METADATA_PATH)
        if xgb_meta is None:
            st.error("XGBoost metadata not found at metadata/model_metadata_v2.json")
        else:
            st.markdown("### XGBoost (Baseline)")
            o3_metrics = _extract_metric_block(xgb_meta.get("o3_metrics", {}))
            no2_metrics = _extract_metric_block(xgb_meta.get("no2_metrics", {}))

            c1, c2 = st.columns(2)
            with c1:
                st.markdown("#### O3 Model")
                if o3_metrics:
                    st.metric("R² Score", f"{o3_metrics.get('r2', float('nan')):.4f}")
                    st.metric("RMSE", f"{o3_metrics.get('rmse', float('nan')):.2f}")
                    st.metric("MAE", f"{o3_metrics.get('mae', float('nan')):.2f}")
                else:
                    st.warning("O3 metrics not found in metadata.")
            with c2:
                st.markdown("#### NO2 Model")
                if no2_metrics:
                    st.metric("R² Score", f"{no2_metrics.get('r2', float('nan')):.4f}")
                    st.metric("RMSE", f"{no2_metrics.get('rmse', float('nan')):.2f}")
                    st.metric("MAE", f"{no2_metrics.get('mae', float('nan')):.2f}")
                else:
                    st.warning("NO2 metrics not found in metadata.")

            gnn_meta = _read_json(GNN_METADATA_PATH)
            if gnn_meta:
                st.markdown("---")
                st.markdown("### GNN + Transformer (Advanced)")
                gnn_o3 = _extract_r2(gnn_meta, ["o3_r2"])
                gnn_no2 = _extract_r2(gnn_meta, ["no2_r2"])
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown("#### O3 Model")
                    st.metric("R² Score", f"{gnn_o3:.4f}" if gnn_o3 is not None else "N/A")
                with c2:
                    st.markdown("#### NO2 Model")
                    st.metric("R² Score", f"{gnn_no2:.4f}" if gnn_no2 is not None else "N/A")

                if o3_metrics and no2_metrics and gnn_o3 is not None and gnn_no2 is not None:
                    st.markdown("### Performance Comparison")
                    comparison_df = pd.DataFrame(
                        {
                            "Model": ["XGBoost", "GNN+Transformer"],
                            "O3 R²": [float(o3_metrics.get("r2", 0.0)), float(gnn_o3)],
                            "NO2 R²": [float(no2_metrics.get("r2", 0.0)), float(gnn_no2)],
                        }
                    )
                    fig = go.Figure()
                    fig.add_trace(go.Bar(name="O3 R²", x=comparison_df["Model"], y=comparison_df["O3 R²"], marker_color="blue"))
                    fig.add_trace(go.Bar(name="NO2 R²", x=comparison_df["Model"], y=comparison_df["NO2 R²"], marker_color="red"))
                    fig.update_layout(barmode="group", yaxis_title="R² Score", height=400)
                    st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("GNN+Transformer metadata not found. Run notebook 07 to train/evaluate.")
    except Exception as e:
        st.error(f"Error loading metadata: {e}")

elif page == "🚨 Alert Monitor":
    st.markdown('<p class="main-header">Alert Monitoring System</p>', unsafe_allow_html=True)
    current_alerts_path = os.path.join(ALERTS_DIR, "current_alerts.json")
    alert_log_path = os.path.join(ALERTS_DIR, "alert_log.csv")
    predictions_sources = [
        os.path.join(BASE_DIR, "unseen_predictions.csv"),
        os.path.join(BASE_DIR, "test_predictions.csv"),
    ]

    top_left, top_mid, top_right = st.columns([1.4, 1.2, 1.4])
    with top_left:
        st.markdown("### Controls")
        if st.button("🔁 Rebuild from Predictions", use_container_width=True):
            loaded_source = None
            predictions_df = None
            for src in predictions_sources:
                if os.path.exists(src):
                    predictions_df = pd.read_csv(src)
                    loaded_source = src
                    break

            if predictions_df is None:
                st.error("No predictions source found. Expected unseen_predictions.csv or test_predictions.csv.")
            else:
                all_alerts, active_alerts = generate_alerts_from_predictions(predictions_df, SITES)
                persist_alerts(active_alerts, alert_log_path)
                refresh_current_alerts(alert_log_path, current_alerts_path)
                st.success(
                    f"Rebuilt from {os.path.basename(loaded_source)} | "
                    f"Classifications: {len(all_alerts)} | Active: {len(active_alerts)}"
                )
    with top_mid:
        st.markdown("### Thresholds")
        st.caption(
            f"O3: Good ≤ {THRESHOLDS['O3']['good']}, Moderate ≤ {THRESHOLDS['O3']['moderate']}, "
            f"Sensitive ≤ {THRESHOLDS['O3']['unhealthy_sensitive']}"
        )
        st.caption(
            f"NO2: Good ≤ {THRESHOLDS['NO2']['good']}, Moderate ≤ {THRESHOLDS['NO2']['moderate']}, "
            f"Sensitive ≤ {THRESHOLDS['NO2']['unhealthy_sensitive']}"
        )

    if os.path.exists(alert_log_path):
        refresh_current_alerts(alert_log_path, current_alerts_path)

    current_alerts = get_current_alerts(current_alerts_path)
    alert_log = pd.read_csv(alert_log_path) if os.path.exists(alert_log_path) else pd.DataFrame()
    if not alert_log.empty and "prediction_datetime" in alert_log.columns:
        alert_log = alert_log.sort_values("prediction_datetime", ascending=False)

    highest_severity = "NONE"
    if current_alerts:
        sev_rank = {"GOOD": 0, "MODERATE": 1, "UNHEALTHY_SENSITIVE": 2, "UNHEALTHY": 3, "HAZARDOUS": 4}
        highest_severity = max((a.get("severity", "GOOD") for a in current_alerts), key=lambda s: sev_rank.get(s, -1))

    with top_right:
        st.markdown("### Snapshot")
        m1, m2, m3 = st.columns(3)
        m1.metric("Active Alerts", len(current_alerts))
        m2.metric("History Rows", int(len(alert_log)))
        m3.metric("Highest Severity", highest_severity)

    st.markdown("---")
    left_col, right_col = st.columns([1.2, 1.8], gap="large")
    with left_col:
        st.markdown("### 🔴 Active Alerts")
        if current_alerts:
            for alert in current_alerts:
                severity = str(alert.get("severity", "UNKNOWN"))
                alert_class = _alert_css_class(severity)
                msg = _alert_message(alert)
                st.markdown(f'<div class="{alert_class}"><b>{severity}</b><br>{msg}</div>', unsafe_allow_html=True)
        else:
            st.success("✅ No active alerts in the latest window.")

    with right_col:
        st.markdown("### 📜 Alert History")
        if alert_log.empty:
            st.info("No alert history available yet. Use 'Rebuild from Predictions' to generate alerts.")
        else:
            filter_col1, filter_col2, filter_col3 = st.columns([1, 1, 1])
            with filter_col1:
                sev_options = ["All"] + sorted([str(x) for x in alert_log.get("severity", pd.Series(dtype=str)).dropna().unique()])
                sev_filter = st.selectbox("Severity", sev_options, index=0)
            with filter_col2:
                pol_options = ["All"] + sorted([str(x) for x in alert_log.get("pollutant", pd.Series(dtype=str)).dropna().unique()])
                pol_filter = st.selectbox("Pollutant", pol_options, index=0)
            with filter_col3:
                row_limit = st.selectbox("Rows", [10, 20, 50, 100], index=1)

            filtered = alert_log.copy()
            if sev_filter != "All" and "severity" in filtered.columns:
                filtered = filtered[filtered["severity"] == sev_filter]
            if pol_filter != "All" and "pollutant" in filtered.columns:
                filtered = filtered[filtered["pollutant"] == pol_filter]
            st.dataframe(filtered.head(int(row_limit)), use_container_width=True)

elif page == "📈 Statistics":
    st.markdown('<p class="main-header">System Statistics</p>', unsafe_allow_html=True)
    df = load_historical_data()
    if df.empty:
        st.warning("No data available for statistics.")
    else:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Total Records", f"{len(df):,}")
        with c2:
            if "datetime" in df.columns:
                days = (pd.to_datetime(df["datetime"]).max() - pd.to_datetime(df["datetime"]).min()).days
                st.metric("Date Range", f"{days} days")
            else:
                st.metric("Date Range", "N/A")
        with c3:
            st.metric("Sites Covered", int(df["site"].nunique()) if "site" in df.columns else 0)

        o3_col = "O3_target" if "O3_target" in df.columns else ("O3" if "O3" in df.columns else None)
        no2_col = "NO2_target" if "NO2_target" in df.columns else ("NO2" if "NO2" in df.columns else None)
        st.markdown("### Overall Pollution Statistics")
        if o3_col and no2_col:
            stats_df = pd.DataFrame(
                {
                    "Pollutant": ["O3", "NO2"],
                    "Mean": [df[o3_col].mean(), df[no2_col].mean()],
                    "Median": [df[o3_col].median(), df[no2_col].median()],
                    "Std Dev": [df[o3_col].std(), df[no2_col].std()],
                    "Min": [df[o3_col].min(), df[no2_col].min()],
                    "Max": [df[o3_col].max(), df[no2_col].max()],
                }
            )
            st.dataframe(stats_df, use_container_width=True)
        else:
            st.info("Target columns not found for statistics.")

    st.markdown("---")
    st.markdown("### Visualization Outputs")

    tab1, tab2, tab3 = st.tabs(
        ["📊 visualization_ready (06)", "🗺️ spatial_analysis (11)", "📁 Files"]
    )

    with tab1:
        if not os.path.isdir(VIS_READY_DIR):
            st.warning("Folder not found: visualization_ready")
        else:
            st.markdown("#### Interactive Visualizations (HTML)")
            html_files = _list_files(VIS_READY_DIR, [".html"])
            if html_files:
                selected_html = st.selectbox(
                    "Choose interactive HTML",
                    html_files,
                    format_func=lambda p: os.path.basename(p),
                    key="vis_html_select",
                )
                _render_html_file(selected_html, height=800)
                st.caption(
                    "Note: internal links inside embedded HTML are disabled to avoid Streamlit route errors. "
                    "Use the selector above to open each HTML output."
                )
            else:
                st.info("No HTML files found.")

            st.markdown("#### Static Charts (PNG)")
            png_files = _list_files(VIS_READY_DIR, [".png"])
            if png_files:
                selected_png = st.selectbox(
                    "Choose static chart",
                    png_files,
                    format_func=lambda p: os.path.basename(p),
                    key="vis_png_select",
                )
                _render_png_file(selected_png)
            else:
                st.info("No PNG files found.")

            eval_json = os.path.join(VIS_READY_DIR, "evaluation_summary.json")
            if os.path.exists(eval_json):
                st.markdown("#### Evaluation Summary JSON")
                st.json(_read_json(eval_json))

    with tab2:
        if not os.path.isdir(SPATIAL_HEATMAPS_DIR):
            st.warning("Folder not found: spatial_analysis/heatmaps")
        else:
            st.markdown("#### Spatial Interactive Heatmaps")
            spatial_html = _list_files(SPATIAL_HEATMAPS_DIR, [".html"])
            if spatial_html:
                selected_spatial_html = st.selectbox(
                    "Choose spatial interactive map",
                    spatial_html,
                    format_func=lambda p: os.path.basename(p),
                    key="spatial_html_select",
                )
                _render_html_file(selected_spatial_html, height=850)
            else:
                st.info("No spatial HTML heatmaps found.")

            st.markdown("#### Spatial Static Heatmaps")
            spatial_png = _list_files(SPATIAL_HEATMAPS_DIR, [".png"])
            if spatial_png:
                selected_spatial_png = st.selectbox(
                    "Choose spatial static map",
                    spatial_png,
                    format_func=lambda p: os.path.basename(p),
                    key="spatial_png_select",
                )
                _render_png_file(selected_spatial_png)
            else:
                st.info("No spatial PNG files found.")

    with tab3:
        st.markdown("#### visualization_ready files")
        vis_files = _list_files(VIS_READY_DIR, [".html", ".png", ".json"])
        st.write(
            [os.path.basename(x) for x in vis_files] if vis_files else "No files found."
        )

        st.markdown("#### spatial_analysis/heatmaps files")
        sp_files = _list_files(SPATIAL_HEATMAPS_DIR, [".html", ".png", ".json"])
        st.write(
            [os.path.basename(x) for x in sp_files] if sp_files else "No files found."
        )

st.sidebar.markdown("---")
st.sidebar.markdown(
    """
**VayuScope**  
Version 2.0  
© 2026 VayuScope Team
"""
)
