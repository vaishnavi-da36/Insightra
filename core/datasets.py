import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from flask import current_app
from werkzeug.utils import secure_filename

from core.database import get_db


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def format_file_size(size_bytes: int) -> str:
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def allowed_file(filename: str) -> bool:
    if not filename or "." not in filename:
        return False
    ext = filename.rsplit(".", 1)[1].lower()
    return ext in current_app.config["ALLOWED_EXTENSIONS"]


def get_extension(filename: str) -> str:
    return filename.rsplit(".", 1)[1].lower()


def _normalize_cell(value):
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return round(float(value), 6) if np.isfinite(value) else ""
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.strftime("%Y-%m-%d %H:%M:%S")
    return str(value)


def _friendly_dtype(dtype) -> str:
    raw = str(dtype)
    if raw.startswith("int"):
        return "Integer"
    if raw.startswith("float"):
        return "Decimal"
    if raw.startswith("bool"):
        return "Boolean"
    if raw.startswith("datetime"):
        return "Date / Time"
    if raw == "object" or raw == "string":
        return "Text"
    return raw


def parse_dataset_file(filepath: Path, extension: str, preview_limit: int = 10) -> dict:
    if extension == "csv":
        df = pd.read_csv(filepath, low_memory=False)
    elif extension in {"xlsx", "xls"}:
        df = pd.read_excel(filepath)
    else:
        raise ValueError("Unsupported file format.")

    if df.empty and len(df.columns) == 0:
        raise ValueError("The uploaded file appears to be empty.")

    row_count = int(df.shape[0])
    column_count = int(df.shape[1])
    total_missing = int(df.isna().sum().sum())

    columns_info = []
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        columns_info.append(
            {
                "name": str(col),
                "dtype": _friendly_dtype(series.dtype),
                "missing_count": missing_count,
                "non_null_count": row_count - missing_count,
            }
        )

    preview_df = df.head(preview_limit)
    preview_data = {
        "columns": [str(c) for c in preview_df.columns],
        "rows": [
            [_normalize_cell(cell) for cell in row]
            for row in preview_df.itertuples(index=False, name=None)
        ],
    }

    return {
        "row_count": row_count,
        "column_count": column_count,
        "total_missing": total_missing,
        "columns_info": columns_info,
        "preview_data": preview_data,
    }


def save_uploaded_dataset(user_id: int, file_storage) -> dict:
    original_name = secure_filename(file_storage.filename or "")
    if not original_name or not allowed_file(original_name):
        raise ValueError("Please upload a valid CSV or Excel (.xlsx, .xls) file.")

    ext = get_extension(original_name)
    stored_name = f"{uuid.uuid4().hex}.{ext}"
    upload_dir = Path(current_app.config["UPLOAD_FOLDER"])
    upload_dir.mkdir(parents=True, exist_ok=True)
    target_path = upload_dir / stored_name

    file_storage.save(str(target_path))
    file_size = target_path.stat().st_size

    if file_size == 0:
        target_path.unlink(missing_ok=True)
        raise ValueError("The uploaded file is empty.")

    try:
        metadata = parse_dataset_file(
            target_path,
            ext,
            preview_limit=current_app.config["PREVIEW_ROW_LIMIT"],
        )
    except Exception:
        target_path.unlink(missing_ok=True)
        raise

    now = utc_now_iso()
    db = get_db()
    cursor = db.execute(
        """
        INSERT INTO datasets (user_id, original_filename, stored_filename, file_extension, file_size_bytes, status, uploaded_at)
        VALUES (?, ?, ?, ?, ?, 'ready', ?)
        """,
        (user_id, original_name, stored_name, ext, file_size, now),
    )
    dataset_id = cursor.lastrowid

    db.execute(
        """
        INSERT INTO dataset_metadata (dataset_id, row_count, column_count, total_missing, columns_json, preview_json)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (
            dataset_id,
            metadata["row_count"],
            metadata["column_count"],
            metadata["total_missing"],
            json.dumps(metadata["columns_info"]),
            json.dumps(metadata["preview_data"]),
        ),
    )

    db.execute(
        """
        INSERT INTO upload_history (user_id, dataset_id, filename, action, file_size_bytes, details, created_at)
        VALUES (?, ?, ?, 'uploaded', ?, ?, ?)
        """,
        (
            user_id,
            dataset_id,
            original_name,
            file_size,
            f"{metadata['row_count']} rows, {metadata['column_count']} columns",
            now,
        ),
    )
    db.commit()

    return {"id": dataset_id, "filename": original_name}


def delete_user_dataset(user_id: int, dataset_id: int) -> bool:
    db = get_db()
    dataset = db.execute(
        "SELECT id, original_filename, stored_filename, file_size_bytes FROM datasets WHERE id = ? AND user_id = ?",
        (dataset_id, user_id),
    ).fetchone()
    if not dataset:
        return False

    file_path = Path(current_app.config["UPLOAD_FOLDER"]) / dataset["stored_filename"]
    file_path.unlink(missing_ok=True)

    now = utc_now_iso()
    db.execute(
        """
        INSERT INTO upload_history (user_id, dataset_id, filename, action, file_size_bytes, details, created_at)
        VALUES (?, NULL, ?, 'deleted', ?, 'Removed from workspace', ?)
        """,
        (user_id, dataset["original_filename"], dataset["file_size_bytes"], now),
    )
    db.execute("DELETE FROM datasets WHERE id = ? AND user_id = ?", (dataset_id, user_id))
    db.commit()
    return True
