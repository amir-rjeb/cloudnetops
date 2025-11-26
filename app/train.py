import os
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

# --- CONFIG ---
BASE = Path(__file__).resolve().parent
DATA_CSV = BASE / "data_set" / "cloud_workload_1000.csv"

OUT_DIR = BASE / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BUNDLE_PATH = OUT_DIR / "model_bundle.pkl"
# If the expected CSV does not exist, try common fallbacks or pick the first CSV found
if not DATA_CSV.exists():
    print(f"Warning: expected dataset not found: {DATA_CSV}")
    # try known alternatives
    for alt_name in ( "cloud_workload_1000.csv"):
        alt = BASE / "data_set" / alt_name
        if alt.exists():
            DATA_CSV = alt
            print(f"Using fallback dataset: {DATA_CSV}")
            break
    else:
        # pick first CSV in folder if any
        csvs = sorted((BASE / "data_set").glob("*.csv"))
        if csvs:
            DATA_CSV = csvs[0]
            print(f"Using available CSV in data_set: {DATA_CSV}")
        else:
            raise FileNotFoundError(f"No CSV dataset found in {BASE / 'data_set'}; please add one.")

OUT_DIR = BASE / "models"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BUNDLE_PATH = OUT_DIR / "model_bundle.pkl"

# --- FEATURES adapted to the new dataset (17 columns)
FEATURES = [
    "cpu", "mem", "net_in", "disk_io", "latency",
    "gpu_usage", "threads", "errors", "read_ops", "write_ops",
    "user_count", "duration", "timestamp",
    "job_type", "scheduler"
]

LABEL_EC2 = "recommended_ec2_type"
LABEL_STORAGE = "recommended_storage"
LABEL_SCALING = "recommended_scaling_action"

# Candidate alternative names for label columns (helps with variant CSVs)
LABEL_CANDIDATES = {
    "ec2": ["recommended_ec2_type", "recommended_ec2", "ec2", "recommended_instance_type"],
    "storage": ["recommended_storage", "recommended_storage_class", "storage", "recommended_disk_type"],
    "scaling": ["recommended_scaling_action", "recommended_scaling", "scaling", "scaling_action"]
}


# -----------------------------
# LOAD CSV
# -----------------------------
def load_df(path: Path):
    print("Loading:", path)

    df = pd.read_csv(path)

    # Convert timestamp to numeric
    try:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df["timestamp"] = df["timestamp"].astype("int64") // 10**9
    except:
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce").fillna(0)

    return df


# -----------------------------
# PREPARE DATA
# -----------------------------
def prepare_X_y(df: pd.DataFrame):
    
    # ensure all features exist
    for f in FEATURES:
        if f not in df.columns:
            print(f"⚠ Missing feature '{f}' → creating column with 0")
            df[f] = 0

    X = df[FEATURES].copy()

    # encode categorical fields
    X["job_type"] = X["job_type"].map({
        "service": 0, "batch": 1, "ai_training": 2
    }).fillna(0).astype(int)

    X["scheduler"] = X["scheduler"].map({
        "fifo": 0, "batch": 1, "realtime": 2
    }).fillna(0).astype(int)

    # -----------------------------
    # AUTO-GENERATE LABELS IF MISSING
    # -----------------------------

    # 1. EC2 TYPE LABEL
    if LABEL_EC2 not in df.columns:
        print("⚠ 'recommended_ec2_type' missing → auto-generating")
        df[LABEL_EC2] = df["cpu"].apply(lambda x:
            "t3.micro" if x < 30 else
            "t3.medium" if x < 60 else
            "m5.large"
        )

    # 2. STORAGE LABEL
    if LABEL_STORAGE not in df.columns:
        print("⚠ 'recommended_storage' missing → auto-generating")
        df[LABEL_STORAGE] = df["disk_io"].apply(lambda x:
            "s3_standard" if x < 200 else
            "s3_intelligent_tiering"
        )

    # 3. SCALING LABEL
    if LABEL_SCALING not in df.columns:
        print("⚠ 'recommended_scaling_action' missing → auto-generating")
        df[LABEL_SCALING] = df["cpu"].apply(lambda x:
            "scale_in" if x < 30 else
            "scale_out" if x > 70 else
            "no_change"
        )

    # extract labels
    y_ec2 = df[LABEL_EC2].astype(str)
    y_storage = df[LABEL_STORAGE].astype(str)
    y_scaling = df[LABEL_SCALING].astype(str)

    return X, y_ec2, y_storage, y_scaling

# -----------------------------
# TRAIN + SAVE
# -----------------------------
def train_and_save():

    df = load_df(DATA_CSV)
    X, y_ec2, y_storage, y_scaling = prepare_X_y(df)

    X_train, X_test, ec2_train, ec2_test, st_train, st_test, sc_train, sc_test = train_test_split(
        X, y_ec2, y_storage, y_scaling, test_size=0.2, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # models
    print("Training EC2 classifier...")
    m_ec2 = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    m_ec2.fit(X_train_scaled, ec2_train)

    print("Training Storage classifier...")
    m_storage = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    m_storage.fit(X_train_scaled, st_train)

    print("Training Scaling classifier...")
    m_scaling = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1)
    m_scaling.fit(X_train_scaled, sc_train)

    print("\n--- EC2 classification report ---")
    print(classification_report(ec2_test, m_ec2.predict(X_test_scaled)))

    # label encoders
    le_ec2 = LabelEncoder().fit(pd.concat([ec2_train, ec2_test]))
    le_storage = LabelEncoder().fit(pd.concat([st_train, st_test]))
    le_scaling = LabelEncoder().fit(pd.concat([sc_train, sc_test]))

    bundle = {
        "scaler": scaler,
        "models": {
            "ec2": m_ec2,
            "storage": m_storage,
            "scaling": m_scaling
        },
        "encoders": {
            "ec2": le_ec2,
            "storage": le_storage,
            "scaling": le_scaling
        },
        "features": FEATURES
    }
    
    joblib.dump(bundle, BUNDLE_PATH)
    print("\n✅ Model bundle saved to:", BUNDLE_PATH)


if __name__ == "__main__":
    train_and_save()