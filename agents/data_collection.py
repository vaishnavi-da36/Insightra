from pathlib import Path
from typing import Any

import pandas as pd

from agents.base import AgentResult, BaseAgent


class DataCollectionAgent(BaseAgent):
    name = "Data Collection Agent"
    step_order = 1

    def run(self, context: dict[str, Any]) -> AgentResult:
        logs: list[str] = []
        file_path = Path(context["file_path"])
        extension = context["file_extension"].lower()
        original_filename = context["original_filename"]

        if not file_path.exists() or not file_path.is_file():
            return AgentResult(
                agent_name=self.name,
                status="failed",
                logs=[f"File not found: {original_filename}"],
                error="Uploaded dataset file could not be accessed.",
            )

        file_size = file_path.stat().st_size
        if file_size == 0:
            return AgentResult(
                agent_name=self.name,
                status="failed",
                logs=["Dataset file is empty (0 bytes)."],
                error="The dataset file is empty.",
            )

        if extension == "csv":
            df = pd.read_csv(file_path, low_memory=False)
            detected_format = "CSV"
        elif extension in {"xlsx", "xls"}:
            df = pd.read_excel(file_path)
            detected_format = "Excel"
        else:
            return AgentResult(
                agent_name=self.name,
                status="failed",
                logs=[f"Unsupported format: .{extension}"],
                error=f"Unsupported file format '.{extension}'.",
            )

        if df.shape[1] == 0:
            return AgentResult(
                agent_name=self.name,
                status="failed",
                logs=["No columns found in the dataset."],
                error="Dataset contains no columns.",
            )

        logs.append(f"Accessed '{original_filename}' ({detected_format}, {file_size:,} bytes).")
        logs.append(f"Loaded {df.shape[0]:,} rows and {df.shape[1]} columns.")

        context["raw_df"] = df
        context["dataset_info"] = {
            "filename": original_filename,
            "format": detected_format,
            "file_size_bytes": file_size,
            "row_count": int(df.shape[0]),
            "column_count": int(df.shape[1]),
            "columns": [str(c) for c in df.columns],
        }

        return AgentResult(
            agent_name=self.name,
            status="completed",
            output=context["dataset_info"],
            logs=logs,
        )
