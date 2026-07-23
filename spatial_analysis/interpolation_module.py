
"""Spatial Interpolation Module for TBP Air Quality System."""

import numpy as np
import json

def haversine_distance(lat1, lon1, lat2, lon2):
    """Calculate haversine distance in km."""
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    return R * c

def interpolate_idw(lat, lon, known_lats, known_lons, known_values, power=2):
    """IDW interpolation."""
    distances = np.array([
        haversine_distance(lat, lon, klat, klon)
        for klat, klon in zip(known_lats, known_lons)
    ])

    if np.min(distances) < 0.001:
        return known_values[np.argmin(distances)]

    weights = 1 / (distances ** power)
    weights /= np.sum(weights)
    return np.sum(weights * known_values)

# Load interpolation data
try:
    data = np.load('spatial_analysis/interpolation_grid.npz')
    KNOWN_LATS = data['known_lats']
    KNOWN_LONS = data['known_lons']
    KNOWN_O3 = data['known_o3']
    KNOWN_NO2 = data['known_no2']
except:
    print("Warning: Interpolation grid not found. Run notebook 11 first.")
    KNOWN_LATS = KNOWN_LONS = KNOWN_O3 = KNOWN_NO2 = None

def predict_at_location(latitude, longitude):
    """Predict pollution at any location."""
    if KNOWN_LATS is None:
        return {"error": "Interpolation data not loaded"}

    o3 = interpolate_idw(latitude, longitude, KNOWN_LATS, KNOWN_LONS, KNOWN_O3)
    no2 = interpolate_idw(latitude, longitude, KNOWN_LATS, KNOWN_LONS, KNOWN_NO2)

    return {
        'latitude': latitude,
        'longitude': longitude,
        'O3': round(float(o3), 2),
        'NO2': round(float(no2), 2),
        'method': 'IDW'
    }
