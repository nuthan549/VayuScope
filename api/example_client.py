"""Example API Client

Demonstrates how to use the TBP Air Quality API.
"""

import requests
import json
from datetime import datetime

# API Configuration
API_URL = "http://localhost:8000"

def get_api_status():
    """Check API status"""
    response = requests.get(f"{API_URL}/")
    return response.json()

def get_sites():
    """Get available sites"""
    response = requests.get(f"{API_URL}/sites")
    return response.json()

def make_prediction(site, dt, features):
    """Make a single prediction"""
    data = {
        "site": site,
        "datetime": dt,
        **features
    }

    response = requests.post(f"{API_URL}/predict", json=data)

    if response.status_code == 200:
        return response.json()
    else:
        raise Exception(f"API Error: {response.status_code} - {response.text}")

if __name__ == "__main__":
    print("TBP Air Quality API Client Example")
    print("=" * 50)

    # Check API status
    print("\n1. Checking API status...")
    status = get_api_status()
    print(f"   Status: {status['status']}")

    # Get sites
    print("\n2. Getting available sites...")
    sites = get_sites()
    print(f"   Found {len(sites)} sites")

    # Make prediction
    print("\n3. Making prediction...")
    features = {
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

    result = make_prediction(
        site=1,
        dt="2024-07-15 14:00:00",
        features=features
    )

    print("\n   Prediction Results:")
    print(f"   Site: {result['site']}")
    print(f"   DateTime: {result['datetime']}")
    print(f"   O3 Prediction: {result['O3_prediction']:.2f} ug/m3")
    print(f"   NO2 Prediction: {result['NO2_prediction']:.2f} ug/m3")
    print(f"   Confidence: {result['confidence']}")

    print("\nAPI client test complete!")
