import os
import sqlite3
from pathlib import Path

from flask import current_app, g


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    full_name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    original_filename TEXT NOT NULL,
    stored_filename TEXT NOT NULL UNIQUE,
    file_extension TEXT NOT NULL,
    file_size_bytes INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'ready',
    uploaded_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS dataset_metadata (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER NOT NULL UNIQUE,
    row_count INTEGER NOT NULL,
    column_count INTEGER NOT NULL,
    total_missing INTEGER NOT NULL,
    columns_json TEXT NOT NULL,
    preview_json TEXT NOT NULL,
    FOREIGN KEY (dataset_id) REFERENCES datasets (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS upload_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    dataset_id INTEGER,
    filename TEXT NOT NULL,
    action TEXT NOT NULL CHECK (action IN ('uploaded', 'deleted')),
    file_size_bytes INTEGER NOT NULL,
    details TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    FOREIGN KEY (dataset_id) REFERENCES datasets (id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_datasets_user_id ON datasets (user_id);
CREATE INDEX IF NOT EXISTS idx_upload_history_user_id ON upload_history (user_id);

CREATE TABLE IF NOT EXISTS analysis_sessions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    dataset_id INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'completed_with_errors', 'failed')),
    cleaned_filename TEXT,
    summary_json TEXT,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    error_message TEXT,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    FOREIGN KEY (dataset_id) REFERENCES datasets (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS agent_executions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    agent_name TEXT NOT NULL,
    step_order INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed', 'skipped')),
    output_json TEXT,
    logs_json TEXT,
    error_message TEXT,
    started_at TEXT NOT NULL,
    completed_at TEXT,
    FOREIGN KEY (session_id) REFERENCES analysis_sessions (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS preprocessing_operations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id INTEGER NOT NULL,
    column_name TEXT,
    operation_type TEXT NOT NULL,
    strategy TEXT NOT NULL,
    affected_count INTEGER NOT NULL DEFAULT 0,
    description TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES analysis_sessions (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_analysis_sessions_user_id ON analysis_sessions (user_id);
CREATE INDEX IF NOT EXISTS idx_agent_executions_session_id ON agent_executions (session_id);
CREATE INDEX IF NOT EXISTS idx_preprocessing_ops_session_id ON preprocessing_operations (session_id);

CREATE TABLE IF NOT EXISTS trained_models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    dataset_id INTEGER NOT NULL,
    algorithm TEXT NOT NULL,
    task_type TEXT NOT NULL CHECK (task_type IN ('classification', 'regression', 'clustering')),
    target_column TEXT,
    model_filename TEXT NOT NULL UNIQUE,
    features_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    is_best INTEGER NOT NULL DEFAULT 0,
    trained_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    FOREIGN KEY (dataset_id) REFERENCES datasets (id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS prediction_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    model_id INTEGER NOT NULL,
    dataset_id INTEGER NOT NULL,
    inputs_json TEXT NOT NULL,
    prediction_result TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    FOREIGN KEY (model_id) REFERENCES trained_models (id) ON DELETE CASCADE,
    FOREIGN KEY (dataset_id) REFERENCES datasets (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_trained_models_user_id ON trained_models (user_id);
CREATE INDEX IF NOT EXISTS idx_trained_models_dataset_id ON trained_models (dataset_id);
CREATE INDEX IF NOT EXISTS idx_prediction_history_user_id ON prediction_history (user_id);

CREATE TABLE IF NOT EXISTS generated_reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    session_id INTEGER NOT NULL,
    dataset_id INTEGER NOT NULL,
    report_title TEXT NOT NULL,
    filename TEXT NOT NULL UNIQUE,
    file_size_bytes INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
    FOREIGN KEY (session_id) REFERENCES analysis_sessions (id) ON DELETE CASCADE,
    FOREIGN KEY (dataset_id) REFERENCES datasets (id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_generated_reports_user_id ON generated_reports (user_id);
"""


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        db_path = Path(current_app.config["DATABASE_PATH"])
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        g.db = conn
    return g.db


def close_db(exception=None) -> None:
    db = g.pop("db", None)
    if db is not None:
        db.close()


def _user_columns(db: sqlite3.Connection) -> set[str]:
    return {row["name"] for row in db.execute("PRAGMA table_info(users)")}


def _migrate_user_roles(db: sqlite3.Connection) -> None:
    """Add role to existing databases. Existing rows stay ordinary users."""
    if "role" in _user_columns(db):
        db.execute(
            "UPDATE users SET role = 'user' WHERE role IS NULL OR role NOT IN ('user', 'admin')"
        )
        return
    db.execute("ALTER TABLE users ADD COLUMN role TEXT NOT NULL DEFAULT 'user'")
    db.execute(
        "UPDATE users SET role = 'user' WHERE role IS NULL OR role NOT IN ('user', 'admin')"
    )


def _promote_verified_admins(db: sqlite3.Connection) -> None:
    """Grant admin to existing accounts named by INSIGHTRA_ADMIN_EMAILS.

    This never creates accounts, never writes a password, and never promotes
    someone who has not already registered. Unsetting the variable does not
    revoke a role that was already stored.
    """
    raw = os.environ.get("INSIGHTRA_ADMIN_EMAILS", "")
    emails = [part.strip().lower() for part in raw.split(",") if part.strip()]
    for email in emails:
        db.execute(
            "UPDATE users SET role = 'admin' WHERE email = ? AND role != 'admin'",
            (email,),
        )


def init_db() -> None:
    db = get_db()
    db.executescript(SCHEMA_SQL)
    _migrate_user_roles(db)
    _promote_verified_admins(db)
    db.commit()
