import csv
import io
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import current_app
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from core.database import get_db


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def _draw_footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#64748b"))
    canvas.drawString(0.75 * inch, 0.45 * inch, "Insightra Analytics Report")
    canvas.drawRightString(letter[0] - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
    canvas.restoreState()


def generate_pdf_report(user_id: int, session_id: int) -> int:
    db = get_db()
    analysis = db.execute(
        """
        SELECT a.id, a.user_id, a.dataset_id, a.status, a.summary_json,
               a.started_at, a.completed_at, d.original_filename, d.file_extension,
               d.file_size_bytes
        FROM analysis_sessions a
        JOIN datasets d ON d.id = a.dataset_id
        WHERE a.id = ?
        """,
        (session_id,),
    ).fetchone()

    if not analysis:
        raise LookupError("Analysis session not found.")
    if analysis["user_id"] != user_id:
        raise PermissionError("You do not have permission to generate a report for this analysis.")

    executions = db.execute(
        """
        SELECT agent_name, step_order, status, output_json, started_at, completed_at
        FROM agent_executions
        WHERE session_id = ?
        ORDER BY step_order ASC
        """,
        (session_id,),
    ).fetchall()

    operations = db.execute(
        """
        SELECT column_name, operation_type, strategy, affected_count, description
        FROM preprocessing_operations
        WHERE session_id = ?
        ORDER BY id ASC
        """,
        (session_id,),
    ).fetchall()

    models = db.execute(
        """
        SELECT algorithm, task_type, target_column, metrics_json, is_best, trained_at
        FROM trained_models
        WHERE dataset_id = ? AND user_id = ?
        ORDER BY trained_at DESC, is_best DESC
        LIMIT 10
        """,
        (analysis["dataset_id"], user_id),
    ).fetchall()

    summary = json.loads(analysis["summary_json"]) if analysis["summary_json"] else {}
    eda_output: dict[str, Any] = {}
    for ex in executions:
        if ex["step_order"] == 3 and ex["output_json"]:
            eda_output = json.loads(ex["output_json"])

    reports_dir = Path(current_app.config["REPORTS_FOLDER"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    filename = f"insightra_report_{session_id}_{uuid.uuid4().hex[:8]}.pdf"
    pdf_path = reports_dir / filename

    doc = SimpleDocTemplate(
        str(pdf_path),
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ReportTitle",
        parent=styles["Heading1"],
        fontSize=20,
        textColor=colors.HexColor("#0f172a"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "SectionTitle",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#1e293b"),
        spaceBefore=14,
        spaceAfter=6,
    )
    body_style = ParagraphStyle(
        "BodyTextClean",
        parent=styles["BodyText"],
        fontSize=9,
        textColor=colors.HexColor("#334155"),
        leading=13,
    )

    table_header_style = TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f1f5f9")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]
    )

    now = _now_iso()
    story = [
        Paragraph("Insightra Analytics Report", title_style),
        Paragraph(
            f"Dataset: <b>{analysis['original_filename']}</b> &nbsp;|&nbsp; "
            f"Analysis ID: #{analysis['id']} &nbsp;|&nbsp; Generated: {now} UTC",
            body_style,
        ),
        Spacer(1, 14),
        Paragraph("Overview", h2_style),
    ]

    overview_rows = [
        ["Metric", "Value"],
        ["Format", analysis["file_extension"].upper()],
        ["Records", f"{summary.get('rows', 'N/A')}"],
        ["Columns", f"{summary.get('columns', 'N/A')}"],
        ["Status", analysis["status"].replace("_", " ").title()],
        ["Started (UTC)", analysis["started_at"]],
        ["Completed (UTC)", analysis["completed_at"] or "—"],
    ]
    story.append(Table(overview_rows, colWidths=[2.2 * inch, 4.5 * inch], style=table_header_style))

    # Key findings
    findings = summary.get("key_findings", [])
    if findings:
        story.append(Paragraph("Key Analytical Findings", h2_style))
        for item in findings:
            story.append(Paragraph(f"• {item}", body_style))

    # Preprocessing summary
    story.append(Paragraph("Preprocessing Summary", h2_style))
    if operations:
        op_rows = [["Operation", "Column", "Strategy", "Affected"]]
        for op in operations:
            op_rows.append(
                [
                    op["operation_type"].replace("_", " ").title(),
                    op["column_name"] or "All",
                    op["strategy"].replace("_", " "),
                    str(op["affected_count"]),
                ]
            )
        story.append(Table(op_rows, colWidths=[1.6 * inch, 1.5 * inch, 2.5 * inch, 1.1 * inch], style=table_header_style))
    else:
        story.append(Paragraph("No preprocessing modifications were required.", body_style))

    # Numerical statistics
    num_stats = eda_output.get("numeric_summary", [])
    if num_stats:
        story.append(Paragraph("Statistical Summary (Numerical Columns)", h2_style))
        stat_rows = [["Column", "Mean", "Median", "Std", "Min", "Max"]]
        for s in num_stats[:15]:
            stat_rows.append(
                [
                    str(s.get("column", ""))[:22],
                    str(s.get("mean", "")),
                    str(s.get("median", "")),
                    str(s.get("std", "")),
                    str(s.get("min", "")),
                    str(s.get("max", "")),
                ]
            )
        story.append(
            Table(stat_rows, colWidths=[2.0 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 1.0 * inch, 1.0 * inch], style=table_header_style)
        )

    # Model evaluation summary
    if models:
        story.append(Paragraph("Machine Learning Results", h2_style))
        model_rows = [["Algorithm", "Task", "Target", "Key Metrics"]]
        for m in models:
            metrics = json.loads(m["metrics_json"])
            if m["task_type"] == "classification":
                metric_str = f"F1: {metrics.get('f1_score')}, Acc: {metrics.get('accuracy')}"
            elif m["task_type"] == "regression":
                metric_str = f"R²: {metrics.get('r2_score')}, RMSE: {metrics.get('rmse')}"
            else:
                metric_str = f"Clusters: {metrics.get('n_clusters')}, Sil: {metrics.get('silhouette_score')}"
            label = m["algorithm"] + (" (Top)" if m["is_best"] else "")
            model_rows.append([label, m["task_type"].title(), m["target_column"] or "—", metric_str])
        story.append(
            Table(model_rows, colWidths=[2.3 * inch, 1.1 * inch, 1.2 * inch, 2.1 * inch], style=table_header_style)
        )

    # Execution pipeline summary
    story.append(Paragraph("Processing Pipeline Summary", h2_style))
    exec_rows = [["Step", "Stage", "Status", "Completed (UTC)"]]
    for ex in executions:
        exec_rows.append([str(ex["step_order"]), ex["agent_name"], ex["status"].title(), ex["completed_at"] or "—"])
    story.append(
        Table(exec_rows, colWidths=[0.6 * inch, 2.8 * inch, 1.3 * inch, 2.0 * inch], style=table_header_style)
    )

    doc.build(story, onFirstPage=_draw_footer, onLaterPages=_draw_footer)

    file_size = pdf_path.stat().st_size
    report_title = f"Report — {analysis['original_filename']} (Run #{analysis['id']})"
    cursor = db.execute(
        """
        INSERT INTO generated_reports (user_id, session_id, dataset_id, report_title, filename, file_size_bytes, created_at)
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (user_id, session_id, analysis["dataset_id"], report_title, filename, file_size, now),
    )
    db.commit()
    return cursor.lastrowid


def build_csv_export(user_id: int, session_id: int, kind: str) -> tuple[str, str]:
    db = get_db()
    analysis = db.execute(
        "SELECT id, user_id, dataset_id, summary_json FROM analysis_sessions WHERE id = ?",
        (session_id,),
    ).fetchone()
    if not analysis:
        raise LookupError("Analysis session not found.")
    if analysis["user_id"] != user_id:
        raise PermissionError("Access denied.")

    buf = io.StringIO()
    writer = csv.writer(buf)

    if kind == "preprocessing":
        writer.writerow(["Column", "Operation", "Strategy", "Affected", "Description"])
        rows = db.execute(
            "SELECT column_name, operation_type, strategy, affected_count, description FROM preprocessing_operations WHERE session_id = ?",
            (session_id,),
        ).fetchall()
        for r in rows:
            writer.writerow([r["column_name"] or "All", r["operation_type"], r["strategy"], r["affected_count"], r["description"]])
        return f"preprocessing_run_{session_id}.csv", buf.getvalue()

    if kind == "statistics":
        ex = db.execute(
            "SELECT output_json FROM agent_executions WHERE session_id = ? AND step_order = 3",
            (session_id,),
        ).fetchone()
        stats = json.loads(ex["output_json"]).get("numeric_summary", []) if ex and ex["output_json"] else []
        writer.writerow(["Column", "Count", "Missing", "Mean", "Median", "Mode", "Std", "Variance", "Min", "Q1", "Q3", "Max", "Skewness", "Kurtosis", "Outliers"])
        for s in stats:
            writer.writerow([
                s.get("column"), s.get("count"), s.get("missing"), s.get("mean"), s.get("median"),
                s.get("mode"), s.get("std"), s.get("variance"), s.get("min"), s.get("q1"),
                s.get("q3"), s.get("max"), s.get("skewness"), s.get("kurtosis"), s.get("outliers"),
            ])
        return f"statistics_run_{session_id}.csv", buf.getvalue()

    if kind == "findings":
        summary = json.loads(analysis["summary_json"]) if analysis["summary_json"] else {}
        writer.writerow(["Finding"])
        for f in summary.get("key_findings", []):
            writer.writerow([f])
        return f"findings_run_{session_id}.csv", buf.getvalue()

    if kind == "models":
        writer.writerow(["Algorithm", "Task", "Target", "Top Performer", "Metrics", "Trained At"])
        rows = db.execute(
            "SELECT algorithm, task_type, target_column, is_best, metrics_json, trained_at FROM trained_models WHERE dataset_id = ? AND user_id = ?",
            (analysis["dataset_id"], user_id),
        ).fetchall()
        for r in rows:
            writer.writerow([r["algorithm"], r["task_type"], r["target_column"] or "", "Yes" if r["is_best"] else "No", r["metrics_json"], r["trained_at"]])
        return f"models_run_{session_id}.csv", buf.getvalue()

    if kind == "predictions":
        writer.writerow(["Algorithm", "Inputs", "Prediction", "Created At"])
        rows = db.execute(
            """
            SELECT m.algorithm, p.inputs_json, p.prediction_result, p.created_at
            FROM prediction_history p
            JOIN trained_models m ON m.id = p.model_id
            WHERE p.dataset_id = ? AND p.user_id = ?
            ORDER BY p.created_at DESC
            """,
            (analysis["dataset_id"], user_id),
        ).fetchall()
        for r in rows:
            writer.writerow([r["algorithm"], r["inputs_json"], r["prediction_result"], r["created_at"]])
        return f"predictions_run_{session_id}.csv", buf.getvalue()

    raise ValueError("Invalid export type.")
