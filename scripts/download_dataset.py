#!/usr/bin/env python3
"""
Download the IBM Telco Customer Churn dataset.
Falls back to generating a high-fidelity synthetic replica if network is unavailable.
Usage:
    python scripts/download_dataset.py
    python scripts/download_dataset.py --synthetic   # force synthetic
"""

import argparse
import os
import sys
import urllib.request
import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

TELCO_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)
OUTPUT_PATH = RAW_DIR / "telco_churn.csv"


def download_real_dataset() -> bool:
    """Attempt to download the real IBM Telco dataset. Returns True on success."""
    print(f"[DOWNLOAD] Fetching Telco Churn dataset from IBM GitHub...")
    try:
        req = urllib.request.Request(
            TELCO_URL,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as resp:
            content = resp.read().decode("utf-8")
        OUTPUT_PATH.write_text(content)
        df = pd.read_csv(OUTPUT_PATH)
        print(f"[DOWNLOAD] Success — {len(df):,} rows, {len(df.columns)} columns")
        print(f"           Saved to {OUTPUT_PATH}")
        return True
    except Exception as exc:
        print(f"[DOWNLOAD] Network unavailable: {exc}")
        return False


def generate_synthetic_telco(n_samples: int = 7043, seed: int = 42) -> pd.DataFrame:
    """
    Generate a high-fidelity synthetic replica of the IBM Telco Churn dataset.
    Preserves the real dataset's column schema, dtypes, and approximate distributions.
    """
    rng = np.random.default_rng(seed)

    gender         = rng.choice(["Male", "Female"], n_samples)
    senior_citizen = rng.choice([0, 1], n_samples, p=[0.84, 0.16])
    partner        = rng.choice(["Yes", "No"], n_samples, p=[0.48, 0.52])
    dependents     = rng.choice(["Yes", "No"], n_samples, p=[0.30, 0.70])
    tenure         = rng.integers(0, 73, n_samples)
    phone_service  = rng.choice(["Yes", "No"], n_samples, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "No", "No phone service",
        rng.choice(["Yes", "No"], n_samples, p=[0.42, 0.58])
    )
    internet_service = rng.choice(
        ["Fiber optic", "DSL", "No"], n_samples, p=[0.44, 0.34, 0.22]
    )
    no_internet = internet_service == "No"

    def internet_addon(yes_p=0.45):
        vals = rng.choice(["Yes", "No"], n_samples, p=[yes_p, 1 - yes_p])
        return np.where(no_internet, "No internet service", vals)

    online_security  = internet_addon(0.29)
    online_backup    = internet_addon(0.34)
    device_protection= internet_addon(0.34)
    tech_support     = internet_addon(0.29)
    streaming_tv     = internet_addon(0.38)
    streaming_movies = internet_addon(0.39)

    contract     = rng.choice(["Month-to-month","One year","Two year"], n_samples, p=[0.55,0.21,0.24])
    paperless    = rng.choice(["Yes", "No"], n_samples, p=[0.59, 0.41])
    payment      = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n_samples, p=[0.34, 0.23, 0.22, 0.21],
    )

    monthly_charges = np.round(rng.uniform(18.0, 118.8, n_samples), 2)
    # Total charges correlates with tenure * monthly_charges
    total_charges = np.where(
        tenure == 0, 0.0,
        np.round(tenure * monthly_charges * rng.uniform(0.85, 1.05, n_samples), 2),
    )

    # Churn probability — calibrated to real dataset's ~26.5% churn rate
    churn_logit = (
        -2.0
        + 1.2  * (contract == "Month-to-month").astype(float)
        - 0.8  * (contract == "Two year").astype(float)
        + 0.9  * (internet_service == "Fiber optic").astype(float)
        - 0.05 * (tenure / 12)
        + 0.4  * (senior_citizen).astype(float)
        - 0.5  * (online_security == "Yes").astype(float)
        - 0.3  * (tech_support == "Yes").astype(float)
        + 0.6  * (payment == "Electronic check").astype(float)
        + 0.008 * monthly_charges
        + rng.normal(0, 0.5, n_samples)
    )
    churn_prob = 1 / (1 + np.exp(-churn_logit))
    churn      = np.where(rng.random(n_samples) < churn_prob, "Yes", "No")

    df = pd.DataFrame({
        "customerID":        [f"SYN-{i:05d}-{rng.integers(1000,9999)}" for i in range(n_samples)],
        "gender":            gender,
        "SeniorCitizen":     senior_citizen,
        "Partner":           partner,
        "Dependents":        dependents,
        "tenure":            tenure,
        "PhoneService":      phone_service,
        "MultipleLines":     multiple_lines,
        "InternetService":   internet_service,
        "OnlineSecurity":    online_security,
        "OnlineBackup":      online_backup,
        "DeviceProtection":  device_protection,
        "TechSupport":       tech_support,
        "StreamingTV":       streaming_tv,
        "StreamingMovies":   streaming_movies,
        "Contract":          contract,
        "PaperlessBilling":  paperless,
        "PaymentMethod":     payment,
        "MonthlyCharges":    monthly_charges,
        "TotalCharges":      total_charges.astype(str),
        "Churn":             churn,
    })
    return df


def main():
    parser = argparse.ArgumentParser(description="Download Telco Churn dataset")
    parser.add_argument("--synthetic", action="store_true", help="Force synthetic generation")
    parser.add_argument("--samples", type=int, default=7043, help="Samples for synthetic mode")
    args = parser.parse_args()

    if not args.synthetic:
        success = download_real_dataset()
    else:
        success = False

    if not success:
        print(f"[DOWNLOAD] Generating synthetic Telco dataset ({args.samples:,} rows)...")
        df = generate_synthetic_telco(n_samples=args.samples)
        df.to_csv(OUTPUT_PATH, index=False)
        churn_rate = (df["Churn"] == "Yes").mean()
        print(f"[DOWNLOAD] Synthetic dataset ready — {len(df):,} rows | Churn: {churn_rate:.1%}")
        print(f"           Saved to {OUTPUT_PATH}")

    print("[DOWNLOAD] Done.")


if __name__ == "__main__":
    main()
