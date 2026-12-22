import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from flask import current_app
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from core.database import get_db

RANDOM_STATE = 42


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def load_dataset_dataframe(file_path: Path, extension: str) -> pd.DataFrame:
    ext = extension.lower()
    if ext == "csv":
        return pd.read_csv(file_path, low_memory=False)
    if ext in {"xlsx", "xls"}:
        return pd.read_excel(file_path)
    raise ValueError(f"Unsupported file format '.{ext}'.")


def infer_task_type(df: pd.DataFrame, target_column: str) -> str:
    series = df[target_column].dropna()
    nunique = int(series.nunique())
    if pd.api.types.is_numeric_dtype(series) and nunique > 10:
        return "regression"
    return "classification"


def inspect_dataset_for_ml(df: pd.DataFrame) -> dict[str, Any]:
    row_count, col_count = df.shape
    numeric_cols = [str(c) for c in df.select_dtypes(include=[np.number]).columns]
    categorical_cols = [str(c) for c in df.columns if str(c) not in numeric_cols]

    candidate_targets: list[dict[str, Any]] = []
    high_cardinality_cols: list[str] = []

    for col in df.columns:
        col_name = str(col)
        series = df[col].dropna()
        nunique = int(series.nunique())
        lower = col_name.lower()

        if col_name in categorical_cols and nunique > 25:
            high_cardinality_cols.append(col_name)

        if lower in {"id", "uuid"} or lower.endswith("_id") or nunique <= 1:
            continue

        if col_name in numeric_cols and nunique > 10:
            candidate_targets.append(
                {
                    "column": col_name,
                    "task_type": "regression",
                    "label": "Regression (Numerical)",
                    "unique_values": nunique,
                }
            )
        elif 2 <= nunique <= 10:
            candidate_targets.append(
                {
                    "column": col_name,
                    "task_type": "classification",
                    "label": "Classification (Categorical)",
                    "unique_values": nunique,
                }
            )

    return {
        "row_count": int(row_count),
        "column_count": int(col_count),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "high_cardinality_columns": high_cardinality_cols,
        "candidate_targets": candidate_targets,
        "clustering_available": len(numeric_cols) >= 2 and row_count >= 10,
    }


def _build_preprocessor(X: pd.DataFrame, scale_numeric: bool = True) -> tuple[ColumnTransformer, list[dict[str, Any]]]:
    numeric_features = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_features = [c for c in X.columns if c not in numeric_features]

    transformers = []
    if numeric_features:
        steps = [("imputer", SimpleImputer(strategy="median"))]
        if scale_numeric:
            steps.append(("scaler", StandardScaler()))
        transformers.append(("num", Pipeline(steps), numeric_features))

    if categorical_features:
        cat_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipeline, categorical_features))

    feature_meta: list[dict[str, Any]] = []
    for col in numeric_features:
        series = X[col].dropna()
        feature_meta.append(
            {
                "name": str(col),
                "type": "numeric",
                "default": round(float(series.median()), 4) if not series.empty else 0.0,
            }
        )
    for col in categorical_features:
        series = X[col].dropna().astype(str)
        top_vals = series.value_counts().index.tolist()[:20]
        feature_meta.append(
            {
                "name": str(col),
                "type": "categorical",
                "options": top_vals,
                "default": top_vals[0] if top_vals else "",
            }
        )

    return ColumnTransformer(transformers=transformers, remainder="drop"), feature_meta


def _select_features(df: pd.DataFrame, target_column: str | None) -> pd.DataFrame:
    feature_df = df.copy()
    if target_column and target_column in feature_df.columns:
        feature_df = feature_df.drop(columns=[target_column])

    drop_cols = []
    for col in feature_df.columns:
        lower = str(col).lower()
        nunique = int(feature_df[col].nunique(dropna=True))
        if lower in {"id", "uuid"} or lower.endswith("_id") or nunique <= 1:
            drop_cols.append(col)
        elif not pd.api.types.is_numeric_dtype(feature_df[col]) and nunique > 50:
            drop_cols.append(col)

    if drop_cols:
        feature_df = feature_df.drop(columns=drop_cols)

    return feature_df


def _save_model_artifact(pipeline: Any) -> str:
    models_dir = Path(current_app.config["MODELS_FOLDER"])
    models_dir.mkdir(parents=True, exist_ok=True)
    filename = f"model_{uuid.uuid4().hex}.joblib"
    joblib.dump(pipeline, models_dir / filename)
    return filename


def train_and_compare(
    user_id: int,
    dataset_id: int,
    task_type: str,
    target_column: str | None = None,
    n_clusters: int = 3,
) -> list[dict[str, Any]]:
    db = get_db()
    dataset = db.execute(
        "SELECT id, user_id, stored_filename, file_extension FROM datasets WHERE id = ?",
        (dataset_id,),
    ).fetchone()
    if not dataset:
        raise LookupError("Dataset not found.")
    if dataset["user_id"] != user_id:
        raise PermissionError("You do not have permission to train models on this dataset.")

    file_path = Path(current_app.config["UPLOAD_FOLDER"]) / dataset["stored_filename"]
    if not file_path.exists():
        raise FileNotFoundError("Dataset file could not be located.")

    df = load_dataset_dataframe(file_path, dataset["file_extension"]).drop_duplicates()

    if task_type == "clustering":
        numeric_df = df.select_dtypes(include=[np.number])
        if numeric_df.shape[1] < 2 or len(numeric_df) < max(6, n_clusters + 1):
            raise ValueError("Clustering requires at least 2 numerical columns and sufficient rows.")

        n_clusters = max(2, min(int(n_clusters), 10, len(numeric_df) - 1))
        preprocessor, feature_meta = _build_preprocessor(numeric_df, scale_numeric=True)
        pipeline = Pipeline(
            [
                ("preprocessor", preprocessor),
                ("model", KMeans(n_clusters=n_clusters, random_state=RANDOM_STATE, n_init="auto")),
            ]
        )
        pipeline.fit(numeric_df)
        transformed = pipeline.named_steps["preprocessor"].transform(numeric_df)
        labels = pipeline.named_steps["model"].labels_
        inertia = float(pipeline.named_steps["model"].inertia_)
        sil_score = (
            round(float(silhouette_score(transformed, labels)), 4)
            if len(set(labels)) > 1 and len(numeric_df) > len(set(labels))
            else None
        )
        metrics = {
            "n_clusters": n_clusters,
            "inertia": round(inertia, 2),
            "silhouette_score": sil_score,
        }
        artifact = _save_model_artifact(pipeline)
        now = _now_iso()
        cursor = db.execute(
            """
            INSERT INTO trained_models
                (user_id, dataset_id, algorithm, task_type, target_column, model_filename, features_json, metrics_json, is_best, trained_at)
            VALUES (?, ?, ?, 'clustering', NULL, ?, ?, ?, 1, ?)
            """,
            (user_id, dataset_id, "K-Means Clustering", artifact, json.dumps(feature_meta), json.dumps(metrics), now),
        )
        db.commit()
        return [{"id": cursor.lastrowid, "algorithm": "K-Means Clustering", "metrics": metrics, "is_best": True}]

    if not target_column or target_column not in df.columns:
        raise ValueError("Please select a valid target column.")

    df = df.dropna(subset=[target_column])
    if len(df) < 20:
        raise ValueError("At least 20 complete rows are required for supervised model training.")

    X = _select_features(df, target_column)
    if X.shape[1] == 0:
        raise ValueError("No suitable feature columns remain after excluding identifiers and high-cardinality text.")

    y = df[target_column]
    inferred = infer_task_type(df, target_column)
    if task_type == "auto":
        task_type = inferred

    if task_type == "classification":
        y = y.astype(str)
        class_counts = y.value_counts()
        stratify = y if (class_counts.min() >= 2 and len(class_counts) >= 2) else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify
        )
        candidates = [
            ("Logistic Regression", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), True),
            ("Decision Tree Classifier", DecisionTreeClassifier(random_state=RANDOM_STATE), False),
            ("Random Forest Classifier", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE), False),
        ]
    else:
        y = pd.to_numeric(y, errors="coerce")
        valid_mask = y.notna()
        X, y = X.loc[valid_mask], y.loc[valid_mask]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE
        )
        candidates = [
            ("Linear Regression", LinearRegression(), True),
            ("Decision Tree Regressor", DecisionTreeRegressor(random_state=RANDOM_STATE), False),
            ("Random Forest Regressor", RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE), False),
        ]

    trained_entries: list[dict[str, Any]] = []
    for algo_name, estimator, scale_num in candidates:
        preprocessor, feature_meta = _build_preprocessor(X_train, scale_numeric=scale_num)
        pipeline = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        if task_type == "classification":
            labels_sorted = sorted(set(y_test.tolist()) | set(preds.tolist()))[:10]
            metrics = {
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "precision": round(float(precision_score(y_test, preds, average="weighted", zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, preds, average="weighted", zero_division=0)), 4),
                "f1_score": round(float(f1_score(y_test, preds, average="weighted", zero_division=0)), 4),
                "confusion_matrix": confusion_matrix(y_test, preds, labels=labels_sorted).tolist(),
                "labels": [str(l) for l in labels_sorted],
            }
            score_key = metrics["f1_score"]
        else:
            mse = float(mean_squared_error(y_test, preds))
            metrics = {
                "mae": round(float(mean_absolute_error(y_test, preds)), 4),
                "mse": round(mse, 4),
                "rmse": round(float(np.sqrt(mse)), 4),
                "r2_score": round(float(r2_score(y_test, preds)), 4),
            }
            score_key = metrics["r2_score"]

        artifact = _save_model_artifact(pipeline)
        trained_entries.append(
            {
                "algorithm": algo_name,
                "artifact": artifact,
                "features": feature_meta,
                "metrics": metrics,
                "score": score_key,
            }
        )

    best_score = max(entry["score"] for entry in trained_entries)
    best_marked = False
    now = _now_iso()
    results: list[dict[str, Any]] = []

    for entry in trained_entries:
        is_best = 1 if (not best_marked and entry["score"] == best_score) else 0
        if is_best:
            best_marked = True
        cursor = db.execute(
            """
            INSERT INTO trained_models
                (user_id, dataset_id, algorithm, task_type, target_column, model_filename, features_json, metrics_json, is_best, trained_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                user_id,
                dataset_id,
                entry["algorithm"],
                task_type,
                target_column,
                entry["artifact"],
                json.dumps(entry["features"]),
                json.dumps(entry["metrics"]),
                is_best,
                now,
            ),
        )
        results.append(
            {
                "id": cursor.lastrowid,
                "algorithm": entry["algorithm"],
                "metrics": entry["metrics"],
                "is_best": bool(is_best),
            }
        )

    db.commit()
    return results


def make_prediction(user_id: int, model_id: int, raw_inputs: dict[str, str]) -> str:
    db = get_db()
    model_row = db.execute(
        """
        SELECT id, user_id, dataset_id, task_type, model_filename, features_json
        FROM trained_models
        WHERE id = ?
        """,
        (model_id,),
    ).fetchone()
    if not model_row:
        raise LookupError("Model not found.")
    if model_row["user_id"] != user_id:
        raise PermissionError("You do not have permission to use this model.")

    models_dir = Path(current_app.config["MODELS_FOLDER"]).resolve()
    model_path = (models_dir / Path(model_row["model_filename"]).name).resolve()
    if not model_path.exists() or model_path.parent != models_dir:
        raise FileNotFoundError("Model artifact is missing.")

    features = json.loads(model_row["features_json"])
    parsed_row: dict[str, Any] = {}
    for feat in features:
        name = feat["name"]
        raw_val = raw_inputs.get(name, "").strip()
        if feat["type"] == "numeric":
            if raw_val == "":
                raise ValueError(f"Please enter a numeric value for '{name}'.")
            try:
                parsed_row[name] = float(raw_val)
            except ValueError as err:
                raise ValueError(f"'{name}' must be a valid number.") from err
        else:
            parsed_row[name] = raw_val if raw_val != "" else feat.get("default", "")

    pipeline = joblib.load(model_path)
    input_df = pd.DataFrame([parsed_row])
    pred = pipeline.predict(input_df)[0]

    if model_row["task_type"] == "clustering":
        result_str = f"Cluster {int(pred)}"
    elif model_row["task_type"] == "regression":
        result_str = f"{round(float(pred), 4)}"
    else:
        result_str = str(pred)

    db.execute(
        """
        INSERT INTO prediction_history (user_id, model_id, dataset_id, inputs_json, prediction_result, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (user_id, model_id, model_row["dataset_id"], json.dumps(parsed_row), result_str, _now_iso()),
    )
    db.commit()
    return result_str


def delete_user_model(user_id: int, model_id: int) -> bool:
    db = get_db()
    model_row = db.execute(
        "SELECT id, model_filename FROM trained_models WHERE id = ? AND user_id = ?",
        (model_id, user_id),
    ).fetchone()
    if not model_row:
        return False

    models_dir = Path(current_app.config["MODELS_FOLDER"]).resolve()
    model_path = (models_dir / Path(model_row["model_filename"]).name).resolve()
    if model_path.parent == models_dir:
        model_path.unlink(missing_ok=True)

    db.execute("DELETE FROM trained_models WHERE id = ? AND user_id = ?", (model_id, user_id))
    db.commit()
    return True
