# src/model.py
"""
Model training, evaluation and persistence helpers for the YouTube churn pipeline.

Main functions:
- load_processed(path) -> pd.DataFrame
- train_model(df, feature_cols, target_col, model_dir, model_filename, ...) -> dict (metrics + model_path)
- evaluate_model(model, X_test, y_test) -> dict (report, auc, confusion_matrix)
- load_model(path) -> sklearn model
- predict(model, df_or_dict) -> dict (prediction, probability)
"""

import os
import time
import logging
from typing import List, Union, Dict, Any

import pandas as pd
import numpy as np
import joblib

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def load_processed(path: str) -> pd.DataFrame:
    """
    Load processed CSV (features + target). Raises FileNotFoundError if missing.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Processed file not found: {path}")
    return pd.read_csv(path)


def _build_pipeline(random_state: int = 42) -> Pipeline:
    """
    Build a sklearn Pipeline: scaler + classifier.
    """
    clf = RandomForestClassifier(n_estimators=200, random_state=random_state, n_jobs=-1, class_weight="balanced")
    pipeline = Pipeline([("scaler", StandardScaler()), ("clf", clf)])
    return pipeline


def evaluate_model(model, X: pd.DataFrame, y: pd.Series) -> Dict[str, Any]:
    """
    Evaluate model on X, y. Returns a dict with classification report, auc (if possible),
    confusion matrix and basic PRF metrics. This version is robust to single-class cases
    (e.g., when DummyClassifier was used).
    """
    result: Dict[str, Any] = {}
    preds = model.predict(X)

    # Try to get positive-class probabilities; if not available, probs = None
    probs = None
    try:
        probs = model.predict_proba(X)[:, 1]
    except Exception:
        probs = None

    # Classification report (stable even if single-class)
    try:
        report = classification_report(y, preds, output_dict=True, zero_division=0)
    except Exception:
        report = {}

    result["classification_report"] = report

    # ROC AUC only when we have probabilities and at least two classes in y
    if probs is not None and len(np.unique(y)) > 1:
        try:
            result["roc_auc"] = float(roc_auc_score(y, probs))
        except Exception:
            result["roc_auc"] = None
    else:
        result["roc_auc"] = None

    # Confusion matrix forced to shape (2,2) using labels [0,1] to avoid shape issues
    try:
        cm = confusion_matrix(y, preds, labels=[0, 1])
        result["confusion_matrix"] = cm.tolist()
    except Exception:
        # fallback: build a trivial 2x2 with zeros
        result["confusion_matrix"] = [[0, 0], [0, 0]]

    # Precision / recall / f1 for binary positive class — robust handling of 'support'
    try:
        p, r, f, s = precision_recall_fscore_support(y, preds, average="binary", zero_division=0)
    except Exception:
        # fallback defaults
        p, r, f, s = 0.0, 0.0, 0.0, None

    # Normalize support to an integer in a safe way
    try:
        if s is None:
            support = int((y == 1).sum())  # number of true positive-class examples
        elif np.isscalar(s):
            support = int(s)
        else:
            support = int(np.sum(s))
    except Exception:
        support = int(len(y))

    result["precision"] = float(p)
    result["recall"] = float(r)
    result["f1"] = float(f)
    result["support"] = support

    return result


def train_model(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "churn_flag",
    model_dir: str = "models",
    model_filename: str = "churn_model.joblib",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Train a model given a processed DataFrame.

    Returns a dict with:
      - model_path
      - train_size, test_size
      - metrics (from evaluate_model on test set)
      - timestamp

    Behavior notes:
      - If dataset too small or single-class, falls back to DummyClassifier to avoid errors.
    """
    os.makedirs(model_dir, exist_ok=True)

    # Ensure feature columns exist
    for c in feature_cols:
        if c not in df.columns:
            logger.warning("Feature column missing from dataframe, creating default zeros: %s", c)
            df[c] = 0

    if target_col not in df.columns:
        logger.warning("Target column '%s' not found. Creating default zeros.", target_col)
        df[target_col] = 0

    X = df[feature_cols].fillna(0)
    y = df[target_col].fillna(0).astype(int)

    # If dataset too small or y single-class, use DummyClassifier
    use_dummy = False
    if len(df) < 10 or len(np.unique(y)) < 2:
        logger.warning("Dataset too small or single-class target. Using DummyClassifier.")
        use_dummy = True

    if use_dummy:
        model = Pipeline([("scaler", StandardScaler()), ("clf", DummyClassifier(strategy="most_frequent"))])
        model.fit(X, y)
        # We will still evaluate even if trivial
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=None)
    else:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
        model = _build_pipeline(random_state=random_state)
        model.fit(X_train, y_train)

    metrics = evaluate_model(model, X_test, y_test)

    # Persist model with timestamped filename (to avoid overwrites)
    timestamp = int(time.time())
    final_filename = f"{os.path.splitext(model_filename)[0]}_{timestamp}.joblib"
    model_path = os.path.join(model_dir, final_filename)
    joblib.dump({"model": model, "feature_columns": feature_cols, "target_col": target_col}, model_path)
    logger.info("Saved model to %s", model_path)

    return {
        "model_path": model_path,
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "metrics": metrics,
        "timestamp": timestamp,
    }


def load_model(path: str):
    """
    Load model artifact previously saved with train_model (returns dict with keys model, feature_columns, target_col).
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


def predict(model_or_artifact: Union[Any, Dict[str, Any]], input_data: Union[pd.DataFrame, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Make a prediction given:
      - model_or_artifact: either the sklearn Pipeline object or the artifact dict returned by load_model()
      - input_data: either a pandas.DataFrame (one row or many) or a dict for a single example

    Returns:
      - predictions: list of predicted labels
      - probabilities: list of positive-class probabilities (or None if unavailable)
      - feature_columns: used feature columns
    """
    # Normalize model/artifact input
    if isinstance(model_or_artifact, dict) and "model" in model_or_artifact:
        artifact = model_or_artifact
        model = artifact["model"]
        feature_cols = artifact.get("feature_columns", None)
    else:
        model = model_or_artifact
        feature_cols = None

    # Normalize input_data to DataFrame
    if isinstance(input_data, dict):
        df = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        df = input_data.copy()
    else:
        raise ValueError("input_data must be a pandas.DataFrame or a dict for a single example")

    # If feature columns known, select/align
    if feature_cols:
        for c in feature_cols:
            if c not in df.columns:
                df[c] = 0
        X = df[feature_cols].fillna(0)
    else:
        X = df.fillna(0)

    preds = model.predict(X).tolist()
    probs = None
    try:
        probs = model.predict_proba(X)[:, 1].tolist()
    except Exception:
        probs = None

    return {"predictions": preds, "probabilities": probs, "feature_columns": feature_cols}
