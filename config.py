"""Application configuration settings for the Customer Segmentation System."""

import os

BASE_DIR = os.path.abspath(os.path.dirname(__file__))


class Config:
    """Default Flask and application configuration."""

    SECRET_KEY = os.environ.get("SECRET_KEY", "customer-segmentation-dev-key")
    DATABASE_PATH = os.path.join(BASE_DIR, "database", "customer_segmentation.db")
    DATA_DIR = os.path.join(BASE_DIR, "data")
    SAMPLE_CUSTOMERS_CSV = os.path.join(DATA_DIR, "sample_customers.csv")
    SAMPLE_TRANSACTIONS_CSV = os.path.join(DATA_DIR, "sample_transactions.csv")
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
    CHARTS_FOLDER = os.path.join(BASE_DIR, "static", "charts")
    MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB max CSV upload
    ALLOWED_EXTENSIONS = {"csv"}

    # Clustering defaults
    DEFAULT_CLUSTERS = 5
    MIN_CLUSTERS = 2
    MAX_CLUSTERS = 8
    RANDOM_STATE = 42
