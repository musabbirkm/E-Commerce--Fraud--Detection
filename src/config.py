"""
Path configuration
Handles all file paths consistently across the project
"""

import os
import sys


class PathConfig:
    """Centralized path management"""

    def __init__(self):
        # Get the project root directory
        if getattr(sys, 'frozen', False):
            # Running as compiled executable
            self.project_root = os.path.dirname(sys.executable)
        else:
            # Running as script - go up two levels from src/config.py
            self.project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

        # Define all paths
        self.RAW_DATA = os.path.join(self.project_root, "data/raw/online_retail_ii.xlsx")
        self.CLEANED_DATA = os.path.join(self.project_root, "data/processed/cleaned_data.csv")
        self.ENGINEERED_DATA = os.path.join(self.project_root, "data/processed/engineered_features.csv")
        self.LABELED_DATA = os.path.join(self.project_root, "data/processed/labeled_data.csv")

        self.MODEL_DIR = os.path.join(self.project_root, "models")
        self.MODEL_PATH = os.path.join(self.MODEL_DIR, "fraud_model.pkl")
        self.SCALER_PATH = os.path.join(self.MODEL_DIR, "scaler.pkl")
        self.FEATURES_PATH = os.path.join(self.MODEL_DIR, "feature_columns.pkl")

        self.REPORT_DIR = os.path.join(self.project_root, "reports")
        self.FIGURES_DIR = os.path.join(self.REPORT_DIR, "figures")

    def ensure_directories(self):
        """Creating all necessary directories if they don't exist"""
        directories = [
            os.path.join(self.project_root, "data/raw"),
            os.path.join(self.project_root, "data/processed"),
            self.MODEL_DIR,
            self.REPORT_DIR,
            self.FIGURES_DIR
        ]

        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            print(f"Ensured directory exists: {directory}")


# global instance
paths = PathConfig()