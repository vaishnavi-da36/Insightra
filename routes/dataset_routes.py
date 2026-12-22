import json

from flask import Blueprint, abort, flash, redirect, render_template, request, session, url_for

from core.auth import login_required, validate_csrf
from core.database import get_db
from core.datasets import delete_user_dataset, save_uploaded_dataset

dataset_bp = Blueprint("datasets", __name__, url_prefix="/datasets")


@dataset_bp.route("/")
@login_required
def list_datasets():
    user_id = session["user_id"]
    db = get_db()
    datasets = db.execute(
        """
        SELECT d.id, d.original_filename, d.file_extension, d.file_size_bytes,
               d.status, d.uploaded_at, m.row_count, m.column_count, m.total_missing
        FROM datasets d
        LEFT JOIN dataset_metadata m ON m.dataset_id = d.id
        WHERE d.user_id = ?
        ORDER BY d.uploaded_at DESC
        """,
        (user_id,),
    ).fetchall()
    return render_template("datasets/list.html", datasets=datasets)


@dataset_bp.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    if request.method == "POST":
        validate_csrf()
        uploaded_file = request.files.get("dataset_file")
        if not uploaded_file or not uploaded_file.filename:
            flash("Please choose a file to upload.", "danger")
            return redirect(url_for("datasets.upload"))

        try:
            result = save_uploaded_dataset(session["user_id"], uploaded_file)
        except ValueError as err:
            flash(str(err), "danger")
            return redirect(url_for("datasets.upload"))
        except ImportError:
            flash("This Excel format could not be read on the server. Please upload a CSV file or contact support.", "danger")
            return redirect(url_for("datasets.upload"))
        except Exception:
            flash("We could not read that file. Please verify it is a valid, uncorrupted CSV or Excel dataset.", "danger")
            return redirect(url_for("datasets.upload"))

        flash(f'"{result["filename"]}" uploaded successfully.', "success")
        return redirect(url_for("datasets.detail", dataset_id=result["id"]))

    return render_template("datasets/upload.html")


@dataset_bp.route("/<int:dataset_id>")
@login_required
def detail(dataset_id: int):
    user_id = session["user_id"]
    db = get_db()
    dataset = db.execute(
        """
        SELECT d.id, d.user_id, d.original_filename, d.file_extension,
               d.file_size_bytes, d.status, d.uploaded_at,
               m.row_count, m.column_count, m.total_missing,
               m.columns_json, m.preview_json
        FROM datasets d
        LEFT JOIN dataset_metadata m ON m.dataset_id = d.id
        WHERE d.id = ?
        """,
        (dataset_id,),
    ).fetchone()

    if not dataset:
        abort(404)
    if dataset["user_id"] != user_id:
        abort(403)

    columns = json.loads(dataset["columns_json"]) if dataset["columns_json"] else []
    preview = json.loads(dataset["preview_json"]) if dataset["preview_json"] else {"columns": [], "rows": []}

    return render_template(
        "datasets/detail.html",
        dataset=dataset,
        columns=columns,
        preview=preview,
    )


@dataset_bp.route("/<int:dataset_id>/delete", methods=["POST"])
@login_required
def delete(dataset_id: int):
    validate_csrf()
    user_id = session["user_id"]
    db = get_db()
    existing = db.execute("SELECT user_id FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
    if not existing:
        abort(404)
    if existing["user_id"] != user_id:
        abort(403)

    delete_user_dataset(user_id, dataset_id)
    flash("Dataset deleted from your workspace.", "success")
    return redirect(url_for("datasets.list_datasets"))


@dataset_bp.route("/history")
@login_required
def history():
    user_id = session["user_id"]
    db = get_db()
    records = db.execute(
        """
        SELECT id, dataset_id, filename, action, file_size_bytes, details, created_at
        FROM upload_history
        WHERE user_id = ?
        ORDER BY created_at DESC
        """,
        (user_id,),
    ).fetchall()
    return render_template("datasets/history.html", records=records)
