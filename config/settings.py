"""
Central configuration — all paths, thresholds, and constants live here.
Load via: from config.settings import settings
"""

from pathlib import Path
from dataclasses import dataclass, field
from typing import List
import os

ROOT = Path(__file__).parent.parent


@dataclass
class DataConfig:
    raw_dir: Path         = ROOT / "data" / "raw"
    processed_dir: Path   = ROOT / "data" / "processed"
    reference_dir: Path   = ROOT / "data" / "reference"
    raw_filename: str     = "telco_churn.csv"
    target_column: str    = "Churn"
    customer_id_col: str  = "customerID"
    test_size: float      = 0.20
    val_size: float       = 0.10
    random_state: int     = 42

    # Telco dataset feature groups
    categorical_features: List[str] = field(default_factory=lambda: [
        "gender", "Partner", "Dependents", "PhoneService", "MultipleLines",
        "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies", "Contract",
        "PaperlessBilling", "PaymentMethod",
    ])
    numeric_features: List[str] = field(default_factory=lambda: [
        "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
    ])
    engineered_features: List[str] = field(default_factory=lambda: [
        "tenure_group", "charges_per_month_ratio", "num_services",
        "has_internet", "is_high_value",
    ])


@dataclass
class TrainingConfig:
    mlflow_tracking_uri: str  = f"sqlite:///{ROOT / 'mlruns' / 'mlflow.db'}"
    experiment_name: str      = "telco-churn-prediction"
    models_dir: Path          = ROOT / "models"
    champion_filename: str    = "champion_model.pkl"
    preprocessor_filename: str= "preprocessor.pkl"
    training_summary_file: str= "training_summary.json"
    random_state: int         = 42

    # Quality gate thresholds — calibrated to IBM Telco dataset
    min_roc_auc: float  = 0.75
    min_f1_score: float = 0.55
    min_precision: float= 0.55
    min_recall: float   = 0.55


@dataclass
class DriftConfig:
    ks_threshold: float          = 0.05   # p-value cutoff for KS test
    feature_drift_ratio: float   = 0.30   # fraction of features that must drift
    target_drift_threshold: float= 0.08   # absolute shift in churn rate
    psi_threshold: float         = 0.20   # Population Stability Index threshold
    reference_filename: str      = "reference_data.csv"
    report_filename: str         = "drift_report.json"


@dataclass
class ServingConfig:
    host: str  = "0.0.0.0"
    port: int  = 8080
    workers: int = 2
    model_path: Path = ROOT / "models" / "champion_model.pkl"
    preprocessor_path: Path = ROOT / "models" / "preprocessor.pkl"
    metadata_path: Path = ROOT / "models" / "training_summary.json"
    log_predictions: bool = True


@dataclass
class MonitoringConfig:
    prometheus_port: int    = 9090
    metrics_prefix: str     = "churn_model"
    drift_check_interval_s: int = 3600   # check drift every hour in production
    logs_dir: Path          = ROOT / "logs"


@dataclass
class Settings:
    data: DataConfig       = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    drift: DriftConfig     = field(default_factory=DriftConfig)
    serving: ServingConfig = field(default_factory=ServingConfig)
    monitoring: MonitoringConfig = field(default_factory=MonitoringConfig)
    environment: str       = os.getenv("ENVIRONMENT", "development")

    def ensure_dirs(self):
        """Create all required directories."""
        for d in [
            self.data.raw_dir, self.data.processed_dir, self.data.reference_dir,
            self.training.models_dir, self.monitoring.logs_dir,
            ROOT / "mlruns",
        ]:
            Path(d).mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
