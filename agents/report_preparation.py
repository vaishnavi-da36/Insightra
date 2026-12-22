from datetime import datetime, timezone
from typing import Any

from agents.base import AgentResult, BaseAgent


class ReportPreparationAgent(BaseAgent):
    name = "Report Preparation Agent"
    step_order = 5

    def run(self, context: dict[str, Any]) -> AgentResult:
        prior_results: list[AgentResult] = context.get("agent_results", [])
        dataset_info = context.get("dataset_info", {})
        eda_output = context.get("eda_output", {})
        ml_output = context.get("ml_prep_output", {})
        operations = context.get("preprocessing_operations", [])

        completed_count = sum(1 for r in prior_results if r.status == "completed")
        failed_count = sum(1 for r in prior_results if r.status == "failed")
        skipped_count = sum(1 for r in prior_results if r.status == "skipped")

        summary = {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "dataset_name": dataset_info.get("filename", "Unknown"),
            "rows": dataset_info.get("row_count", 0),
            "columns": dataset_info.get("column_count", 0),
            "preprocessing_steps_recorded": len(operations),
            "key_findings": eda_output.get("findings", []),
            "ml_suitable": ml_output.get("suitable_for_prediction", False),
            "recommended_algorithms": [r["algorithm"] for r in ml_output.get("recommendations", [])],
            "agent_counts": {
                "completed": completed_count,
                "failed": failed_count,
                "skipped": skipped_count,
            },
            "cleaned_filename": context.get("cleaned_filename"),
        }

        logs = [
            f"Compiled results from {len(prior_results)} preceding agent(s) "
            f"({completed_count} completed, {failed_count} failed, {skipped_count} skipped).",
            "Structured analysis summary prepared.",
        ]

        return AgentResult(
            agent_name=self.name,
            status="completed",
            output=summary,
            logs=logs,
        )
