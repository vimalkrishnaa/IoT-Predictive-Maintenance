import os
from typing import List, Tuple
import re
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline


EXPECTED_COLUMNS = [
    "Timestamp",
    "Machine ID",
    "Vibration",
    "Acoustic Signal",
    "Temperature",
    "Current",
    "IMF_1",
    "IMF_2",
    "IMF_3",
    "Label",
]


def _read_csvs_from_path(input_path: str) -> pd.DataFrame:
    if os.path.isdir(input_path):
        frames: List[pd.DataFrame] = []
        for root, _, files in os.walk(input_path):
            for f in files:
                if f.lower().endswith(".csv"):
                    frames.append(pd.read_csv(os.path.join(root, f)))
        if not frames:
            raise FileNotFoundError(f"No CSV files found in directory: {input_path}")
        return pd.concat(frames, ignore_index=True)
    elif os.path.isfile(input_path):
        return pd.read_csv(input_path)
    else:
        raise FileNotFoundError(f"Path not found: {input_path}")


def load_dataset(input_path: str) -> pd.DataFrame:
    df = _read_csvs_from_path(input_path)
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        print("Warning: dataset missing expected columns:", missing)
    return df


def _normalize(s: str) -> str:
    s2 = re.sub(r"[^0-9a-zA-Z]+", "_", s.strip().lower())
    return s2.strip("_")


def _flexible_rename(df: pd.DataFrame) -> pd.DataFrame:
    mapping = {}
    norm_to_orig = { _normalize(c): c for c in df.columns }

    for key in ["timestamp", "time", "date", "datetime", "ts"]:
        if key in norm_to_orig:
            mapping[norm_to_orig[key]] = "Timestamp"
            break

    for key in ["machine_id", "machineid", "machine", "machine_id_", "machine_name", "id_machine"]:
        if key in norm_to_orig:
            mapping[norm_to_orig[key]] = "Machine ID"
            break
    if "machine id" in norm_to_orig and "Machine ID" not in mapping.values():
        mapping[norm_to_orig["machine id"]] = "Machine ID"

    for key in ["label", "target", "y", "fault", "failure", "is_faulty", "status"]:
        if key in norm_to_orig:
            mapping[norm_to_orig[key]] = "Label"
            break

    if mapping:
        print("Applying column renames:", mapping)
        df = df.rename(columns=mapping)
    return df


# Public alias for reuse
flexible_rename = _flexible_rename


def preprocess_data(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
    split_strategy: str = "random",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ColumnTransformer, pd.Index, pd.Index, List[str], pd.DataFrame]:
    print("Parsing timestamps and basic cleaning...")
    df = df.copy()

    if "Machine_ID" in df.columns and "Machine ID" not in df.columns:
        df = df.rename(columns={"Machine_ID": "Machine ID"})

    df = _flexible_rename(df)

    if "Timestamp" not in df.columns:
        raise KeyError("Timestamp column not found. Please ensure your dataset has a timestamp column.")

    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df = df.dropna(subset=["Timestamp"]).reset_index(drop=True)

    if "Label" not in df.columns:
        raise ValueError("'Label' column is required for supervised learning.")

    # Coerce numeric sensor columns if present
    numeric_candidates = [
        c for c in ["Vibration", "Acoustic Signal", "Temperature", "Current", "IMF_1", "IMF_2", "IMF_3"]
        if c in df.columns
    ]
    for col in numeric_candidates:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Coerce label to int
    df["Label"] = pd.to_numeric(df["Label"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["Label"])  # remove rows with missing label
    df["Label"] = df["Label"].astype(int)

    meta_columns = [c for c in ["Timestamp", "Machine ID", "Label"] if c in df.columns]
    meta_df = df[meta_columns].copy()

    numeric_columns = [
        c for c in df.select_dtypes(include=[np.number]).columns if c != "Label"
    ]
    categorical_columns = [c for c in ["Machine ID"] if c in df.columns]

    feature_columns = numeric_columns + categorical_columns
    if not feature_columns:
        raise ValueError("No feature columns detected.")

    X = df[feature_columns].copy()
    y = df["Label"].astype(int)

    split_strategy = (split_strategy or "random").lower()

    if split_strategy == "time":
        print("Using time-based split...")
        order = df["Timestamp"].argsort(kind="mergesort")
        cutoff = int(len(df) * (1 - test_size))
        train_idx = order[:cutoff]
        test_idx = order[cutoff:]
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    elif split_strategy == "group" and "Machine ID" in df.columns:
        print("Using group-based split by Machine ID...")
        gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        (train_idx, test_idx) = next(gss.split(X, y, groups=df["Machine ID"]))
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    else:
        print("Using random split...")
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y if y.nunique() > 1 else None,
        )
        train_idx, test_idx = X_train.index, X_test.index

    print("Building preprocessing pipeline...")
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_columns),
            ("cat", categorical_transformer, categorical_columns),
        ]
    )

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        preprocessor,
        pd.Index(train_idx),
        pd.Index(test_idx),
        meta_columns,
        meta_df,
    )
