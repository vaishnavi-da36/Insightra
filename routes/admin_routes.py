from flask import Blueprint, flash, redirect, render_template, request, session, url_for

from core.auth import (
    admin_required,
    get_current_user,
    is_verified_admin,
    login_user,
    safe_next_url,
    validate_csrf,
    verify_password,
)
from core.database import get_db

admin_bp = Blueprint("admin", __name__, url_prefix="/admin")


@admin_bp.route("/login", methods=["GET", "POST"])
def login():
    user = get_current_user()
    if (
        request.method == "GET"
        and user is not None
        and is_verified_admin(user)
        and session.get("portal") == "admin"
    ):
        return redirect(url_for("admin.dashboard"))

    if request.method == "POST":
        validate_csrf()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        # Role is never accepted from the form.
        if not email or not password:
            flash("Please enter both your email address and password.", "danger")
        else:
            db = get_db()
            account = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
            password_ok = bool(account) and verify_password(account["password_hash"], password)
            if password_ok and is_verified_admin(account) and login_user(account, portal="admin"):
                next_url = safe_next_url(request.args.get("next", ""), portal="admin")
                if next_url:
                    return redirect(next_url)
                return redirect(url_for("admin.dashboard"))
            flash("Invalid email address or password.", "danger")

    return render_template("auth/admin_login.html")


@admin_bp.route("/")
@admin_required
def dashboard():
    db = get_db()
    stats = {
        "users": _count(db, "SELECT COUNT(*) AS count FROM users"),
        "admins": _count(db, "SELECT COUNT(*) AS count FROM users WHERE role = 'admin'"),
        "datasets": _count(db, "SELECT COUNT(*) AS count FROM datasets"),
        "analyses": _count(db, "SELECT COUNT(*) AS count FROM analysis_sessions"),
        "models": _count(db, "SELECT COUNT(*) AS count FROM trained_models"),
        "predictions": _count(db, "SELECT COUNT(*) AS count FROM prediction_history"),
        "reports": _count(db, "SELECT COUNT(*) AS count FROM generated_reports"),
        "storage": db.execute(
            "SELECT COALESCE(SUM(file_size_bytes), 0) AS total FROM datasets"
        ).fetchone()["total"],
    }
    users = db.execute(
        """
        SELECT
            u.id,
            u.full_name,
            u.email,
            u.role,
            u.created_at,
            (SELECT COUNT(*) FROM datasets d WHERE d.user_id = u.id) AS dataset_count,
            (SELECT COUNT(*) FROM analysis_sessions a WHERE a.user_id = u.id) AS analysis_count,
            (SELECT COUNT(*) FROM trained_models m WHERE m.user_id = u.id) AS model_count,
            (SELECT COUNT(*) FROM prediction_history p WHERE p.user_id = u.id) AS prediction_count,
            (SELECT COUNT(*) FROM generated_reports r WHERE r.user_id = u.id) AS report_count
        FROM users u
        ORDER BY u.created_at ASC, u.id ASC
        """
    ).fetchall()
    return render_template("admin/dashboard.html", stats=stats, users=users)


def _count(db, sql: str) -> int:
    return db.execute(sql).fetchone()["count"]
