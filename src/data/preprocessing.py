"""
Preprocessing Pipeline
Builds a reproducible sklearn ColumnTransformer that handles:
  - Ordinal / One-Hot encoding of categoricals
  - Standard scaling of numerics
  - Consistent feature ordering for training and serving
"""

import logging
import joblib
from pathlib import Path
from typing import Tuple, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config.settings import settings

logger = logging.getLogger(__name__)

# Features that are already binary / numeric — scale only
NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges",
                "charges_per_month_ratio", "num_services", "has_internet", "is_high_value"]

# Low-cardinality binary yes/no columns — ordinal encode (Yes=1, No=0)
BINARY_COLS = [
    "gender", "Partner", "Dependents", "PhoneService", "PaperlessBilling",
]

# High-cardinality or multi-class categoricals — one-hot encode
OHE_COLS = [
    "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod", "tenure_group",
]


def build_preprocessor() -> ColumnTransformer:
    """Return an unfitted ColumnTransformer preprocessor."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])
    binary_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            categories=[["Female", "Male"]] +
                       [["No", "Yes"]] * (len(BINARY_COLS) - 1),
            handle_unknown="use_encoded_value",
            unknown_value=-1,
        )),
    ])
    ohe_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num",    numeric_pipe,  NUMERIC_COLS),
            ("binary", binary_pipe,   BINARY_COLS),
            ("ohe",    ohe_pipe,      OHE_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def fit_preprocessor(
    train_df: pd.DataFrame,
) -> Tuple[ColumnTransformer, np.ndarray, np.ndarray]:
    """
    Fit the preprocessor on training data.
    Returns (fitted_preprocessor, X_train_transformed, y_train).
    """
    target = settings.data.target_column
    X_train = train_df.drop(columns=[target])
    y_train = train_df[target].values

    preprocessor = build_preprocessor()
    X_train_t = preprocessor.fit_transform(X_train)

    # Persist fitted preprocessor
    out_path = settings.training.models_dir / settings.training.preprocessor_filename
    joblib.dump(preprocessor, out_path)
    logger.info(f"[PREPROCESS] Preprocessor saved → {out_path}")
    logger.info(f"[PREPROCESS] Output shape: {X_train_t.shape}")

    return preprocessor, X_train_t, y_train


def transform(
    preprocessor: ColumnTransformer,
    df: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply a fitted preprocessor to val or test data."""
    target = settings.data.target_column
    X = df.drop(columns=[target], errors="ignore")
    y = df[target].values if target in df.columns else None
    return preprocessor.transform(X), y


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Return ordered feature names after transformation."""
    return list(preprocessor.get_feature_names_out())


def load_preprocessor(path: Path = None) -> ColumnTransformer:
    path = path or settings.training.models_dir / settings.training.preprocessor_filename
    if not path.exists():
        raise FileNotFoundError(f"Preprocessor not found at {path}. Run the pipeline first.")
    return joblib.load(path)
