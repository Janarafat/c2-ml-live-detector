"""
dataset_processing.py
=====================
Loads, validates, and builds the processed training dataset.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


RAW_DIR = Path("ml/data/raw")
PROCESSED_DIR = Path("ml/data/processed")
FEATURES_PATH = Path("testing/models/c2_features.pkl")

LABEL_COLUMN = "Label"
BENIGN_LABEL = "Benign"

# Default label map covers BH-KSU23 ("Malicious") and UWF ("Command_and_Control").
# Pass a custom dict to override.
DEFAULT_LABEL_MAP: dict[str, int] = {
    "Benign":              0,
    "Malicious":           1,
    "Command_and_Control": 1,
}

NON_FEATURE_COLUMNS = {
    "Flow ID", "Src IP", "Dst IP", "Source IP", "Destination IP",
    "Timestamp", LABEL_COLUMN,
}

# These are the ONLY features that zeek_live_features.py can derive from a
# live Zeek conn.log.  All 78-feature CICFlowMeter columns that Zeek does not
# produce (IAT stats, header lengths, window sizes, active/idle windows) are
# intentionally excluded so that training distribution == inference distribution.
ZEEK_COMPATIBLE_FEATURES: set[str] = {
    "Src Port",
    "Dst Port",
    "Flow Duration",
    "Tot Fwd Pkts",
    "Tot Bwd Pkts",
    "TotLen Fwd Pkts",
    "TotLen Bwd Pkts",
    "Fwd Pkt Len Max",
    "Fwd Pkt Len Min",
    "Fwd Pkt Len Mean",
    "Bwd Pkt Len Max",
    "Bwd Pkt Len Min",
    "Bwd Pkt Len Mean",
    "Flow Byts/s",
    "Flow Pkts/s",
    "Fwd Pkts/s",
    "Bwd Pkts/s",
    "Down/Up Ratio",
    "Pkt Len Min",
    "Pkt Len Max",
    "Pkt Len Mean",
    "Pkt Size Avg",
    "Fwd Seg Size Avg",
    "Bwd Seg Size Avg",
    "FIN Flag Cnt",
    "SYN Flag Cnt",
    "RST Flag Cnt",
    "ACK Flag Cnt",
    "Subflow Fwd Pkts",
    "Subflow Fwd Byts",
    "Subflow Bwd Pkts",
    "Subflow Bwd Byts",
}


# ---------------------------------------------------------------------------
# Archive extraction helpers
# ---------------------------------------------------------------------------

def extract_raw_archive(raw_dir: str | Path = RAW_DIR) -> Path:
    """Extract the first .rar or .zip archive found in ml/data/raw."""
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)

    archives = sorted(raw_dir.glob("*.rar")) + sorted(raw_dir.glob("*.zip"))
    if not archives:
        raise FileNotFoundError(
            "Put the dataset archive in ml/data/raw/ first.")

    archive_path = archives[0]
    extract_dir = raw_dir / archive_path.stem
    extract_dir.mkdir(parents=True, exist_ok=True)

    if archive_path.suffix.lower() == ".zip":
        shutil.unpack_archive(str(archive_path), str(extract_dir))
    else:
        tool = shutil.which("unrar") or shutil.which(
            "7z") or shutil.which("7za")
        if not tool:
            raise RuntimeError(
                "RAR extraction needs unrar or 7z. "
                "In Colab install: !apt-get install -y unrar p7zip-full"
            )
        if Path(tool).name.lower().startswith("unrar"):
            cmd = [tool, "x", "-o+", str(archive_path), str(extract_dir) + "/"]
        else:
            cmd = [tool, "x", str(archive_path), f"-o{extract_dir}", "-y"]
        subprocess.run(cmd, check=True)

    print(f"Archive:      {archive_path}")
    print(f"Extracted to: {extract_dir}")
    return extract_dir


def find_dataset_csv(raw_dir: str | Path = RAW_DIR) -> Path:
    """Find the main CSV file.  Prefer a *_full.csv if it exists."""
    raw_dir = Path(raw_dir)
    full_files = sorted(raw_dir.rglob("*_full.csv"))
    if full_files:
        return full_files[0]
    csv_files = sorted(raw_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            "No CSV file found under ml/data/raw/. Extract the dataset first."
        )
    return csv_files[0]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_raw_dataset(csv_path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [str(c).strip() for c in df.columns]
    return df


def show_columns_and_labels(df: pd.DataFrame) -> None:
    print("Columns:")
    for col in df.columns:
        print(f"  {col}")
    if LABEL_COLUMN not in df.columns:
        raise ValueError(
            f"Expected label column {LABEL_COLUMN!r}.  Found: {list(df.columns)}"
        )
    print(f"\nLabel counts ({LABEL_COLUMN}):")
    print(df[LABEL_COLUMN].value_counts(dropna=False).to_string())


# ---------------------------------------------------------------------------
# Main dataset builder
# ---------------------------------------------------------------------------

def build_processed_dataset(
    csv_path:      str | Path,
    output_path:   str | Path = PROCESSED_DIR / "training_data.csv",
    features_path: str | Path = FEATURES_PATH,
    label_map:     dict[str, int] | None = None,
    zeek_only:     bool = True,
) -> pd.DataFrame:
    """
    Load raw dataset, apply label mapping, restrict to Zeek-compatible
    features, clean infinities/NaNs, and save processed CSV + feature list.

    Parameters
    ----------
    csv_path      : Path to the raw dataset CSV.
    output_path   : Where to write the processed training CSV.
    features_path : Where to write the serialised feature list (.pkl + .json).
    label_map     : Maps raw label strings → 0/1.  Defaults to DEFAULT_LABEL_MAP.
    zeek_only     : If True (default), keep only ZEEK_COMPATIBLE_FEATURES.
                    Set to False only for offline offline-only experiments.
    """
    if label_map is None:
        label_map = DEFAULT_LABEL_MAP

    df = load_raw_dataset(csv_path)

    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"Expected label column {LABEL_COLUMN!r}.")

    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip()
    df["label"] = df[LABEL_COLUMN].map(label_map)
    df["original_label"] = df[LABEL_COLUMN]

    unmapped = df["label"].isna().sum()
    if unmapped > 0:
        unknown = df.loc[df["label"].isna(), LABEL_COLUMN].unique().tolist()
        raise ValueError(
            f"{unmapped} rows have labels not in label_map: {unknown}\n"
            f"Pass a custom label_map dict to handle them."
        )
    df["label"] = df["label"].astype(int)

    # --- Build numeric feature list ---
    feature_columns: list[str] = []
    for col in df.columns:
        if col in NON_FEATURE_COLUMNS or col in {"label", "original_label"}:
            continue
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.notna().mean() >= 0.95:
            df[col] = numeric
            feature_columns.append(col)

    if zeek_only:
        feature_columns = [
            c for c in feature_columns if c in ZEEK_COMPATIBLE_FEATURES]

    if not feature_columns:
        raise ValueError(
            "No Zeek-compatible features found in this dataset.  "
            "Check ZEEK_COMPATIBLE_FEATURES or set zeek_only=False."
        )

    # --- Clean ---
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df[feature_columns] = df[feature_columns].fillna(
        df[feature_columns].median(numeric_only=True)
    ).fillna(0)

    ordered_cols = feature_columns + ["label", "original_label"]
    processed = (
        df[ordered_cols]
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

    # --- Save ---
    output_path = Path(output_path)
    features_path = Path(features_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features_path.parent.mkdir(parents=True, exist_ok=True)

    processed.to_csv(output_path, index=False)
    joblib.dump(feature_columns, features_path)
    features_path.with_suffix(".json").write_text(
        json.dumps(feature_columns, indent=2), encoding="utf-8"
    )

    print(f"Processed dataset : {output_path}")
    print(
        f"Feature list      : {features_path}  ({len(feature_columns)} features)")
    print(f"Rows              : {len(processed)}")
    print(f"\nBinary label distribution:")
    print(processed["label"].value_counts().sort_index().to_string())

    return processed
