import json

from flask import Blueprint, abort, flash, redirect, render_template, session, url_for

from agents.orchestrator import AnalysisOrchestrator
from core.auth import login_required, validate_csrf
from core.database import get_db

analysis_bp = Blueprint("analysis", __name__, url_prefix="/analysis")


@analysis_bp.route("/")
@login_required
def list_analyses():
    user_id = session["user_id"]
    db = get_db()
    sessions_rows = db.execute(
        """
        SELECT a.id, a.dataset_id, a.status, a.started_at, a.completed_at,
               a.error_message, d.original_filename, d.file_extension
        FROM analysis_sessions a
        JOIN datasets d ON d.id = a.dataset_id
        WHERE a.user_id = ?
        ORDER BY a.started_at DESC
        """,
        (user_id,),
    ).fetchall()
    return render_template("analysis/list.html", sessions=sessions_rows)


@analysis_bp.route("/run/<int:dataset_id>", methods=["POST"])
@login_required
def start(dataset_id: int):
    validate_csrf()
    user_id = session["user_id"]
    orchestrator = AnalysisOrchestrator()
    try:
        session_id = orchestrator.run_for_dataset(user_id, dataset_id)
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)
    except Exception:
        flash("Unable to complete analysis for this dataset. Please try again.", "danger")
        return redirect(url_for("datasets.detail", dataset_id=dataset_id))

    flash("Analysis completed. Review the structured results below.", "success")
    return redirect(url_for("analysis.detail", session_id=session_id))


@analysis_bp.route("/<int:session_id>")
@login_required
def detail(session_id: int):
    user_id = session["user_id"]
    db = get_db()
    analysis_row = db.execute(
        """
        SELECT a.id, a.user_id, a.dataset_id, a.status, a.cleaned_filename,
               a.summary_json, a.started_at, a.completed_at, a.error_message,
               d.original_filename, d.file_extension
        FROM analysis_sessions a
        JOIN datasets d ON d.id = a.dataset_id
        WHERE a.id = ?
        """,
        (session_id,),
    ).fetchone()

    if not analysis_row:
        abort(404)
    if analysis_row["user_id"] != user_id:
        abort(403)

    executions_rows = db.execute(
        """
        SELECT id, agent_name, step_order, status, output_json, logs_json,
               error_message, started_at, completed_at
        FROM agent_executions
        WHERE session_id = ?
        ORDER BY step_order ASC
        """,
        (session_id,),
    ).fetchall()

    operations = db.execute(
        """
        SELECT column_name, operation_type, strategy, affected_count, description, created_at
        FROM preprocessing_operations
        WHERE session_id = ?
        ORDER BY id ASC
        """,
        (session_id,),
    ).fetchall()

    executions = []
    for row in executions_rows:
        executions.append(
            {
                "id": row["id"],
                "agent_name": row["agent_name"],
                "step_order": row["step_order"],
                "status": row["status"],
                "output": json.loads(row["output_json"]) if row["output_json"] else {},
                "logs": json.loads(row["logs_json"]) if row["logs_json"] else [],
                "error_message": row["error_message"],
                "started_at": row["started_at"],
                "completed_at": row["completed_at"],
            }
        )

    summary = json.loads(analysis_row["summary_json"]) if analysis_row["summary_json"] else {}

    return render_template(
        "analysis/detail.html",
        analysis=analysis_row,
        summary=summary,
        executions=executions,
        operations=operations,
    )
