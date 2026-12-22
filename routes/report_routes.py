import json
from pathlib import Path

import numpy as np
import pandas as pd
from flask import (
    Blueprint,
    Response,
    abort,
    current_app,
    flash,
    jsonify,
    redirect,
    render_template,
    request,
    send_file,
    session,
    url_for,
)

from core.auth import login_required, validate_csrf
from core.database import get_db
from core.ml_engine import load_dataset_dataframe
from core.reports import build_csv_export, generate_pdf_report

report_bp = Blueprint("reports", __name__, url_prefix="/reports")


@report_bp.route("/")
@login_required
def list_reports():
    user_id = session["user_id"]
    db = get_db()
    reports = db.execute(
        """
        SELECT r.id, r.session_id, r.dataset_id, r.report_title, r.filename,
               r.file_size_bytes, r.created_at, d.original_filename
        FROM generated_reports r
        JOIN datasets d ON d.id = r.dataset_id
        WHERE r.user_id = ?
        ORDER BY r.created_at DESC
        """,
        (user_id,),
    ).fetchall()

    sessions_list = db.execute(
        """
        SELECT a.id, d.original_filename, a.status, a.started_at
        FROM analysis_sessions a
        JOIN datasets d ON d.id = a.dataset_id
        WHERE a.user_id = ? AND a.status IN ('completed', 'completed_with_errors')
        ORDER BY a.started_at DESC
        """,
        (user_id,),
    ).fetchall()

    return render_template("reports/list.html", reports=reports, sessions=sessions_list)


@report_bp.route("/generate/<int:session_id>", methods=["POST"])
@login_required
def generate(session_id: int):
    validate_csrf()
    try:
        generate_pdf_report(session["user_id"], session_id)
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)
    except Exception:
        flash("Unable to generate PDF report for this analysis.", "danger")
        return redirect(url_for("analysis.detail", session_id=session_id))

    flash("PDF report generated successfully.", "success")
    return redirect(url_for("reports.list_reports"))


@report_bp.route("/<int:report_id>/download")
@login_required
def download(report_id: int):
    db = get_db()
    report = db.execute(
        "SELECT id, user_id, filename, report_title FROM generated_reports WHERE id = ?",
        (report_id,),
    ).fetchone()
    if not report:
        abort(404)
    if report["user_id"] != session["user_id"]:
        abort(403)

    reports_dir = Path(current_app.config["REPORTS_FOLDER"]).resolve()
    pdf_path = (reports_dir / Path(report["filename"]).name).resolve()
    if not pdf_path.exists() or pdf_path.parent != reports_dir:
        abort(404)

    return send_file(pdf_path, as_attachment=True, download_name=report["filename"])


@report_bp.route("/<int:report_id>/delete", methods=["POST"])
@login_required
def delete(report_id: int):
    validate_csrf()
    db = get_db()
    report = db.execute(
        "SELECT id, user_id, filename FROM generated_reports WHERE id = ?",
        (report_id,),
    ).fetchone()
    if not report:
        abort(404)
    if report["user_id"] != session["user_id"]:
        abort(403)

    reports_dir = Path(current_app.config["REPORTS_FOLDER"]).resolve()
    pdf_path = (reports_dir / Path(report["filename"]).name).resolve()
    if pdf_path.parent == reports_dir:
        pdf_path.unlink(missing_ok=True)

    db.execute("DELETE FROM generated_reports WHERE id = ? AND user_id = ?", (report_id, session["user_id"]))
    db.commit()
    flash("Report deleted.", "success")
    return redirect(url_for("reports.list_reports"))


@report_bp.route("/export/<int:session_id>/<kind>")
@login_required
def export_csv(session_id: int, kind: str):
    try:
        filename, csv_content = build_csv_export(session["user_id"], session_id, kind)
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)
    except ValueError:
        abort(400)

    return Response(
        csv_content,
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@report_bp.route("/visualize/<int:dataset_id>")
@login_required
def visualize(dataset_id: int):
    db = get_db()
    dataset = db.execute(
        "SELECT id, user_id, original_filename, stored_filename, file_extension FROM datasets WHERE id = ?",
        (dataset_id,),
    ).fetchone()
    if not dataset:
        abort(404)
    if dataset["user_id"] != session["user_id"]:
        abort(403)

    file_path = Path(current_app.config["UPLOAD_FOLDER"]) / dataset["stored_filename"]
    try:
        df = load_dataset_dataframe(file_path, dataset["file_extension"])
    except Exception:
        flash("Unable to load dataset for visualization.", "danger")
        return redirect(url_for("datasets.detail", dataset_id=dataset_id))

    numeric_cols = [str(c) for c in df.select_dtypes(include=[np.number]).columns]
    all_cols = [str(c) for c in df.columns]
    return render_template(
        "reports/visualize.html",
        dataset=dataset,
        numeric_columns=numeric_cols,
        all_columns=all_cols,
    )


@report_bp.route("/api/chart-data/<int:dataset_id>")
@login_required
def chart_data(dataset_id: int):
    db = get_db()
    dataset = db.execute(
        "SELECT id, user_id, stored_filename, file_extension FROM datasets WHERE id = ?",
        (dataset_id,),
    ).fetchone()
    if not dataset:
        abort(404)
    if dataset["user_id"] != session["user_id"]:
        abort(403)

    chart_type = request.args.get("type", "bar")
    x_col = request.args.get("x", "")
    y_col = request.args.get("y", "")

    file_path = Path(current_app.config["UPLOAD_FOLDER"]) / dataset["stored_filename"]
    df = load_dataset_dataframe(file_path, dataset["file_extension"])

    if chart_type == "missing":
        missing = df.isna().sum()
        return jsonify({
            "labels": [str(c) for c in missing.index],
            "values": [int(v) for v in missing.values],
            "label": "Missing Values",
        })

    if chart_type == "histogram":
        if x_col not in df.columns or not pd.api.types.is_numeric_dtype(df[x_col]):
            return jsonify({"error": "Select a numerical column for a histogram."}), 400
        series = df[x_col].dropna()
        if series.empty:
            return jsonify({"error": "Column has no numeric data."}), 400
        counts, edges = np.histogram(series, bins=min(12, max(4, int(np.sqrt(len(series))))))
        labels = [f"{edges[i]:.1f}–{edges[i+1]:.1f}" for i in range(len(counts))]
        return jsonify({"labels": labels, "values": [int(c) for c in counts], "label": x_col})

    if chart_type == "scatter":
        if x_col not in df.columns or y_col not in df.columns:
            return jsonify({"error": "Select valid X and Y columns."}), 400
        if not (pd.api.types.is_numeric_dtype(df[x_col]) and pd.api.types.is_numeric_dtype(df[y_col])):
            return jsonify({"error": "Scatter plots require two numerical columns."}), 400
        sample = df[[x_col, y_col]].dropna().head(300)
        points = [{"x": float(r[0]), "y": float(r[1])} for r in sample.itertuples(index=False, name=None)]
        return jsonify({"points": points, "xLabel": x_col, "yLabel": y_col})

    # Bar / Pie / Line on value counts of x_col
    if x_col not in df.columns:
        return jsonify({"error": "Select a valid column."}), 400
    counts = df[x_col].dropna().astype(str).value_counts().head(15)
    return jsonify({
        "labels": counts.index.tolist(),
        "values": [int(v) for v in counts.values],
        "label": f"Count of {x_col}",
    })


@report_bp.route("/compare")
@login_required
def compare():
    user_id = session["user_id"]
    db = get_db()
    all_sessions = db.execute(
        """
        SELECT a.id, a.dataset_id, a.status, a.summary_json, a.started_at, a.completed_at,
               d.original_filename
        FROM analysis_sessions a
        JOIN datasets d ON d.id = a.dataset_id
        WHERE a.user_id = ?
        ORDER BY a.started_at DESC
        """,
        (user_id,),
    ).fetchall()

    left_id = request.args.get("left", type=int)
    right_id = request.args.get("right", type=int)
    left_item = None
    right_item = None

    for row in all_sessions:
        parsed = {
            "id": row["id"],
            "filename": row["original_filename"],
            "status": row["status"],
            "started_at": row["started_at"],
            "completed_at": row["completed_at"],
            "summary": json.loads(row["summary_json"]) if row["summary_json"] else {},
        }
        if left_id and row["id"] == left_id:
            left_item = parsed
        if right_id and row["id"] == right_id:
            right_item = parsed

    return render_template(
        "reports/compare.html",
        sessions=all_sessions,
        left=left_item,
        right=right_item,
    )
