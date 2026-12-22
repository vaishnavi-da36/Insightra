import re
import secrets
from functools import wraps
from urllib.parse import unquote

from flask import abort, flash, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from core.database import get_db

EMAIL_PATTERN = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def hash_password(password: str) -> str:
    return generate_password_hash(password)


def verify_password(password_hash: str, password: str) -> bool:
    return check_password_hash(password_hash, password)


def is_valid_email(email: str) -> bool:
    return bool(email and len(email) <= 254 and EMAIL_PATTERN.match(email))


def get_csrf_token() -> str:
    token = session.get("csrf_token")
    if not token:
        token = secrets.token_hex(24)
        session["csrf_token"] = token
    return token


def validate_csrf() -> None:
    submitted = request.form.get("csrf_token", "")
    expected = session.get("csrf_token", "")
    if not expected or not secrets.compare_digest(submitted, expected):
        abort(403)


def get_current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None
    db = get_db()
    return db.execute(
        "SELECT id, full_name, email, role, created_at FROM users WHERE id = ?",
        (user_id,),
    ).fetchone()


def is_verified_admin(user_row) -> bool:
    if user_row is None:
        return False
    role = user_row["role"] if "role" in user_row.keys() else None
    return role == "admin"


def login_user(user_row, portal: str = "user") -> bool:
    """Start a session for one portal. Admin portal refuses non-admin accounts."""
    if portal not in ("user", "admin"):
        portal = "user"
    if portal == "admin" and not is_verified_admin(user_row):
        return False
    session.clear()
    session["user_id"] = user_row["id"]
    session["portal"] = portal
    session["csrf_token"] = secrets.token_hex(24)
    return True


def safe_next_url(next_url: str | None, portal: str) -> str | None:
    """Allow only same-site relative paths, and keep each portal in its own area."""
    if not next_url:
        return None
    candidate = next_url.strip()
    if (
        not candidate.startswith("/")
        or candidate.startswith("//")
        or candidate.startswith("/\\")
    ):
        return None
    if any(char in candidate for char in ("\\", "\r", "\n", "\t")):
        return None
    decoded = unquote(candidate)
    if (
        not decoded.startswith("/")
        or decoded.startswith("//")
        or decoded.startswith("/\\")
        or ".." in decoded
        or any(char in decoded for char in ("\\", "\r", "\n", "\t"))
    ):
        return None
    lowered = decoded.lower()
    if portal == "admin":
        if not lowered.startswith("/admin") or lowered.startswith("/admin/login"):
            return None
        return decoded
    if lowered.startswith("/admin"):
        return None
    return decoded


def logout_user() -> None:
    session.clear()


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            flash("Please sign in to continue.", "warning")
            return redirect(url_for("auth.login", next=request.path))
        return view(*args, **kwargs)

    return wrapped


def admin_required(view):
    """Authorize from the database role and the admin-portal session, not from form input."""

    @wraps(view)
    def wrapped(*args, **kwargs):
        user = get_current_user()
        if user is None:
            flash("Please sign in through the admin portal.", "warning")
            return redirect(url_for("admin.login", next=request.path))
        if not is_verified_admin(user):
            abort(403)
        if session.get("portal") != "admin":
            flash("Sign in through the admin portal to open administration.", "warning")
            return redirect(url_for("admin.login", next=request.path))
        return view(*args, **kwargs)

    return wrapped
