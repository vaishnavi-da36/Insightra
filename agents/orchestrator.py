import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from flask import current_app

from agents.base import AgentResult, BaseAgent
from agents.data_collection import DataCollectionAgent
from agents.data_preprocessing import DataPreprocessingAgent
from agents.eda import ExploratoryDataAnalysisAgent
from agents.ml_preparation import MLPreparationAgent
from agents.report_preparation import ReportPreparationAgent
from core.database import get_db


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


class AnalysisOrchestrator:
    def __init__(self) -> None:
        self.agents: list[BaseAgent] = [
            DataCollectionAgent(),
            DataPreprocessingAgent(),
            ExploratoryDataAnalysisAgent(),
            MLPreparationAgent(),
            ReportPreparationAgent(),
        ]

    def run_for_dataset(self, user_id: int, dataset_id: int) -> int:
        db = get_db()
        dataset = db.execute(
            """
            SELECT id, user_id, original_filename, stored_filename, file_extension
            FROM datasets
            WHERE id = ?
            """,
            (dataset_id,),
        ).fetchone()

        if not dataset:
            raise LookupError("Dataset not found.")
        if dataset["user_id"] != user_id:
            raise PermissionError("You do not have permission to analyze this dataset.")

        started_at = _now_iso()
        cursor = db.execute(
            """
            INSERT INTO analysis_sessions (user_id, dataset_id, status, started_at)
            VALUES (?, ?, 'running', ?)
            """,
            (user_id, dataset_id, started_at),
        )
        session_id = cursor.lastrowid
        db.commit()

        context: dict[str, Any] = {
            "session_id": session_id,
            "user_id": user_id,
            "dataset_id": dataset_id,
            "original_filename": dataset["original_filename"],
            "file_extension": dataset["file_extension"],
            "file_path": str(Path(current_app.config["UPLOAD_FOLDER"]) / dataset["stored_filename"]),
            "processed_dir": str(current_app.config["PROCESSED_FOLDER"]),
            "agent_results": [],
        }

        any_failed = False
        first_error: str | None = None
        summary_output: dict[str, Any] | None = None

        for agent in self.agents:
            agent_started = _now_iso()
            exec_cursor = db.execute(
                """
                INSERT INTO agent_executions (session_id, agent_name, step_order, status, started_at)
                VALUES (?, ?, ?, 'running', ?)
                """,
                (session_id, agent.name, agent.step_order, agent_started),
            )
            exec_id = exec_cursor.lastrowid
            db.commit()

            try:
                result = agent.run(context)
            except Exception as exc:
                result = AgentResult(
                    agent_name=agent.name,
                    status="failed",
                    output={},
                    logs=[f"Execution error: {exc}"],
                    error=str(exc),
                )

            if result.status == "failed":
                any_failed = True
                if first_error is None:
                    first_error = result.error

            if isinstance(agent, DataPreprocessingAgent) and result.status == "completed":
                for op in context.get("preprocessing_operations", []):
                    db.execute(
                        """
                        INSERT INTO preprocessing_operations
                            (session_id, column_name, operation_type, strategy, affected_count, description, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            session_id,
                            op.get("column_name"),
                            op["operation_type"],
                            op["strategy"],
                            int(op.get("affected_count", 0)),
                            op["description"],
                            _now_iso(),
                        ),
                    )

            if isinstance(agent, ReportPreparationAgent) and result.status == "completed":
                summary_output = result.output

            db.execute(
                """
                UPDATE agent_executions
                SET status = ?, output_json = ?, logs_json = ?, error_message = ?, completed_at = ?
                WHERE id = ?
                """,
                (
                    result.status,
                    json.dumps(result.output),
                    json.dumps(result.logs),
                    result.error,
                    _now_iso(),
                    exec_id,
                ),
            )
            db.commit()
            context["agent_results"].append(result)

        final_status = "completed_with_errors" if any_failed else "completed"
        if all(r.status in {"failed", "skipped"} for r in context["agent_results"][:-1]):
            final_status = "failed"

        db.execute(
            """
            UPDATE analysis_sessions
            SET status = ?, cleaned_filename = ?, summary_json = ?, error_message = ?, completed_at = ?
            WHERE id = ?
            """,
            (
                final_status,
                context.get("cleaned_filename"),
                json.dumps(summary_output) if summary_output else None,
                first_error,
                _now_iso(),
                session_id,
            ),
        )
        db.commit()

        return session_id
