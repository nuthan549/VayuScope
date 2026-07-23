"""API Configuration"""

import os

class Settings:
    API_TITLE = "TBP Air Quality Forecasting API"
    API_VERSION = "1.0.0"
    API_DESCRIPTION = "Real-time air quality predictions for Delhi NCR"

    # Paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    METADATA_DIR = os.path.join(BASE_DIR, "metadata")

    # Server
    HOST = "0.0.0.0"
    PORT = 8000

    # CORS
    CORS_ORIGINS = ["*"]  # In production, specify allowed domains

settings = Settings()
