from datetime import datetime, timezone

from flask import Blueprint, flash, redirect, render_template, request, session, url_for

from core.auth import (
    get_current_user,
    hash_password,
    is_valid_email,
    is_verified_admin,
    login_user,
    logout_user,
    safe_next_url,
    validate_csrf,
    verify_password,
)
from core.database import get_db

auth_bp = Blueprint("auth", __name__)


def _redirect_for_session():
    user = get_current_user()
    if user is None:
        return None
    if session_portal_is_admin(user):
        return redirect(url_for("admin.dashboard"))
    return redirect(url_for("dashboard.index"))


def session_portal_is_admin(user) -> bool:
    return session.get("portal") == "admin" and is_verified_admin(user)


@auth_bp.route("/portals", methods=["GET"])
def portals():
    existing = _redirect_for_session()
    if existing is not None:
        return existing
    return render_template("auth/portals.html")


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    existing = _redirect_for_session()
    if existing is not None:
        return existing

    if request.method == "POST":
        validate_csrf()
        full_name = request.form.get("full_name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if len(full_name) < 2 or len(full_name) > 100:
            flash("Please enter your full name (2 to 100 characters).", "danger")
        elif not is_valid_email(email):
            flash("Please enter a valid email address.", "danger")
        elif len(password) < 8:
            flash("Password must be at least 8 characters long.", "danger")
        elif password != confirm_password:
            flash("Passwords do not match.", "danger")
        else:
            db = get_db()
            existing = db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
            if existing:
                flash("An account with this email address already exists.", "danger")
            else:
                created_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
                password_hash = hash_password(password)
                cursor = db.execute(
                    """
                    INSERT INTO users (full_name, email, password_hash, role, created_at)
                    VALUES (?, ?, ?, 'user', ?)
                    """,
                    (full_name, email, password_hash, created_at),
                )
                db.commit()
                user = db.execute("SELECT * FROM users WHERE id = ?", (cursor.lastrowid,)).fetchone()
                login_user(user)
                flash("Your account has been created. Welcome to Insightra.", "success")
                return redirect(url_for("dashboard.index"))

    return render_template("auth/register.html")


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    existing = _redirect_for_session()
    if existing is not None:
        return existing

    if request.method == "POST":
        validate_csrf()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not email or not password:
            flash("Please enter both your email address and password.", "danger")
        else:
            db = get_db()
            user = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
            if user and verify_password(user["password_hash"], password) and login_user(user, portal="user"):
                next_url = safe_next_url(request.args.get("next", ""), portal="user")
                if next_url:
                    return redirect(next_url)
                return redirect(url_for("dashboard.index"))
            flash("Invalid email address or password.", "danger")

    return render_template("auth/login.html")


@auth_bp.route("/logout", methods=["POST"])
def logout():
    validate_csrf()
    logout_user()
    flash("You have been signed out.", "info")
    return redirect(url_for("auth.portals"))
