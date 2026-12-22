from flask import Blueprint, redirect, render_template, session, url_for

from core.auth import get_current_user, is_verified_admin, login_required
from core.database import get_db

dashboard_bp = Blueprint("dashboard", __name__)


@dashboard_bp.route("/")
def home():
    user = get_current_user()
    if user is None:
        return redirect(url_for("auth.portals"))
    if session.get("portal") == "admin" and is_verified_admin(user):
        return redirect(url_for("admin.dashboard"))
    return redirect(url_for("dashboard.index"))


@dashboard_bp.route("/dashboard")
@login_required
def index():
    user_id = session["user_id"]
    db = get_db()

    total_datasets = db.execute(
        "SELECT COUNT(*) AS count FROM datasets WHERE user_id = ?",
        (user_id,),
    ).fetchone()["count"]

    total_analyses = db.execute(
        "SELECT COUNT(*) AS count FROM analysis_sessions WHERE user_id = ?",
        (user_id,),
    ).fetchone()["count"]

    total_models = db.execute(
        "SELECT COUNT(*) AS count FROM trained_models WHERE user_id = ?",
        (user_id,),
    ).fetchone()["count"]

    total_predictions = db.execute(
        "SELECT COUNT(*) AS count FROM prediction_history WHERE user_id = ?",
        (user_id,),
    ).fetchone()["count"]

    total_storage = db.execute(
        "SELECT COALESCE(SUM(file_size_bytes), 0) AS total FROM datasets WHERE user_id = ?",
        (user_id,),
    ).fetchone()["total"]

    recent_datasets = db.execute(
        """
        SELECT d.id, d.original_filename, d.file_extension, d.file_size_bytes,
               d.uploaded_at, m.row_count, m.column_count
        FROM datasets d
        LEFT JOIN dataset_metadata m ON m.dataset_id = d.id
        WHERE d.user_id = ?
        ORDER BY d.uploaded_at DESC
        LIMIT 5
        """,
        (user_id,),
    ).fetchall()

    recent_activity = db.execute(
        """
        SELECT filename, action, details, created_at
        FROM upload_history
        WHERE user_id = ?
        ORDER BY created_at DESC
        LIMIT 6
        """,
        (user_id,),
    ).fetchall()

    return render_template(
        "dashboard/index.html",
        total_datasets=total_datasets,
        total_analyses=total_analyses,
        total_models=total_models,
        total_predictions=total_predictions,
        total_storage=total_storage,
        recent_datasets=recent_datasets,
        recent_activity=recent_activity,
    )
