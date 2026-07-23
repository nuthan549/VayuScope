# TBP Air Quality Forecasting API

Real-time prediction API for O3 and NO2 pollution levels.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run API Server
```bash
cd api
python app.py
```

Or using uvicorn:
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### 3. Access API
- API: http://localhost:8000
- Interactive Docs: http://localhost:8000/docs
- Alternative Docs: http://localhost:8000/redoc

## API Endpoints

### GET /
API information and status

### GET /health
Health check

### GET /sites
Get available monitoring sites

### GET /models/info
Get model metadata

### POST /predict
Make a single prediction

**Request Body:**
```json
{
  "site": 1,
  "datetime": "2024-07-15 14:00:00",
  "O3_forecast": 45.0,
  "NO2_forecast": 38.0,
  "T_forecast": 303.5,
  "q_forecast": 0.012,
  "u_forecast": 2.5,
  "v_forecast": 1.8,
  "w_forecast": 0.1,
  "NO2_satellite": 35.2,
  "HCHO_satellite": 12.5,
  "ratio_satellite": 2.8
}
```

**Response:**
```json
{
  "site": 1,
  "datetime": "2024-07-15 14:00:00",
  "O3_prediction": 48.32,
  "NO2_prediction": 41.15,
  "confidence": "high",
  "model_version": "v2.0"
}
```

### POST /predict_batch
Make batch predictions

### GET /alerts/config
Get configured alert thresholds for O3 and NO2.

### GET /alerts/current
Get active alerts from `alerts/current_alerts.json`.

### GET /alerts/history?limit=100
Get historical alerts from `alerts/alert_log.csv`.

### POST /alerts/evaluate
Evaluate alert levels for provided prediction values and optionally persist active alerts.

## Alert System Behavior

- Every `/predict` call now evaluates O3/NO2 alert severity.
- Active alerts (`UNHEALTHY_SENSITIVE`, `UNHEALTHY`, `HAZARDOUS`) are persisted to:
  - `alerts/alert_log.csv`
  - `alerts/current_alerts.json`
- Response includes:
  - `o3_severity`, `no2_severity`
  - `active_alerts` count
  - `alerts` (O3 + NO2 alert records)

## Example Usage (Python)

```python
import requests

# Single prediction
url = "http://localhost:8000/predict"
data = {
    "site": 1,
    "datetime": "2024-07-15 14:00:00",
    "O3_forecast": 45.0,
    "NO2_forecast": 38.0,
    "T_forecast": 303.5,
    "q_forecast": 0.012,
    "u_forecast": 2.5,
    "v_forecast": 1.8,
    "w_forecast": 0.1
}

response = requests.post(url, json=data)
print(response.json())
```

## Deployment

### Docker (Recommended)
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
```

### Production Server
```bash
gunicorn -w 4 -k uvicorn.workers.UvicornWorker app:app --bind 0.0.0.0:8000
```
