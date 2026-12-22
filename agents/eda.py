from typing import Any

import numpy as np
import pandas as pd

from agents.base import AgentResult, BaseAgent


class ExploratoryDataAnalysisAgent(BaseAgent):
    name = "Exploratory Data Analysis Agent"
    step_order = 3

    def run(self, context: dict[str, Any]) -> AgentResult:
        df: pd.DataFrame | None = context.get("cleaned_df")
        if df is None:
            df = context.get("raw_df")
        if df is None:
            return AgentResult(
                agent_name=self.name,
                status="skipped",
                logs=["Skipped because no dataset was available for exploration."],
                error="Missing input dataset.",
            )

        logs: list[str] = []
        numeric_cols = list(df.select_dtypes(include=[np.number]).columns)
        categorical_cols = [c for c in df.columns if c not in numeric_cols]

        logs.append(
            f"Identified {len(numeric_cols)} numerical column(s) and {len(categorical_cols)} categorical/other column(s)."
        )

        # Descriptive statistics for numeric columns
        numeric_summary: list[dict[str, Any]] = []
        for col in numeric_cols:
            series = df[col].dropna()
            if series.empty:
                continue
            skew_val = float(series.skew()) if len(series) >= 3 else 0.0
            kurt_val = float(series.kurtosis()) if len(series) >= 4 else 0.0
            mode_series = series.mode()
            mode_val = round(float(mode_series.iloc[0]), 4) if not mode_series.empty else None
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            outlier_count = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum()) if iqr > 0 else 0
            if skew_val > 1:
                shape = "Right-skewed"
            elif skew_val < -1:
                shape = "Left-skewed"
            else:
                shape = "Approximately symmetric"
            numeric_summary.append(
                {
                    "column": str(col),
                    "count": int(series.count()),
                    "missing": int(df[col].isna().sum()),
                    "mean": round(float(series.mean()), 4),
                    "median": round(float(series.median()), 4),
                    "mode": mode_val,
                    "std": round(float(series.std()), 4) if len(series) > 1 else 0.0,
                    "variance": round(float(series.var()), 4) if len(series) > 1 else 0.0,
                    "min": round(float(series.min()), 4),
                    "q1": round(q1, 4),
                    "q3": round(q3, 4),
                    "p10": round(float(series.quantile(0.10)), 4),
                    "p90": round(float(series.quantile(0.90)), 4),
                    "max": round(float(series.max()), 4),
                    "skewness": round(skew_val, 3),
                    "kurtosis": round(kurt_val, 3),
                    "outliers": outlier_count,
                    "distribution": shape,
                }
            )

        # Categorical summaries
        categorical_summary: list[dict[str, Any]] = []
        for col in categorical_cols[:15]:
            series = df[col].dropna()
            if series.empty:
                continue
            value_counts = series.astype(str).value_counts()
            top_value = str(value_counts.index[0])
            top_count = int(value_counts.iloc[0])
            categorical_summary.append(
                {
                    "column": str(col),
                    "unique_count": int(series.nunique()),
                    "top_value": top_value,
                    "top_count": top_count,
                    "top_share_pct": round((top_count / len(series)) * 100, 1),
                }
            )

        # Top correlations
        correlations: list[dict[str, Any]] = []
        if len(numeric_cols) >= 2:
            corr_matrix = df[numeric_cols].corr(numeric_only=True)
            seen = set()
            for col_a in corr_matrix.columns:
                for col_b in corr_matrix.columns:
                    if col_a == col_b or (col_b, col_a) in seen:
                        continue
                    seen.add((col_a, col_b))
                    val = corr_matrix.loc[col_a, col_b]
                    if pd.isna(val):
                        continue
                    abs_val = abs(float(val))
                    if abs_val >= 0.4:
                        strength = "Strong" if abs_val >= 0.7 else "Moderate"
                        direction = "positive" if val > 0 else "negative"
                        correlations.append(
                            {
                                "column_a": str(col_a),
                                "column_b": str(col_b),
                                "coefficient": round(float(val), 4),
                                "interpretation": f"{strength} {direction} correlation",
                            }
                        )
            correlations.sort(key=lambda x: abs(x["coefficient"]), reverse=True)
            correlations = correlations[:10]
            logs.append(f"Found {len(correlations)} notable correlation pair(s) (|r| >= 0.4).")
        else:
            logs.append("Correlation analysis skipped (fewer than 2 numerical columns).")

        # Findings summary
        findings: list[str] = [
            f"Dataset contains {df.shape[0]:,} records across {df.shape[1]} columns ({len(numeric_cols)} numerical, {len(categorical_cols)} categorical/other)."
        ]
        if correlations:
            top = correlations[0]
            findings.append(
                f"Highest correlation is between '{top['column_a']}' and '{top['column_b']}' (r = {top['coefficient']})."
            )
        skewed = [n["column"] for n in numeric_summary if n["distribution"] != "Approximately symmetric"]
        if skewed:
            findings.append(f"Skewed numerical distributions observed in: {', '.join(skewed[:5])}.")

        output = {
            "numerical_columns": [str(c) for c in numeric_cols],
            "categorical_columns": [str(c) for c in categorical_cols],
            "numeric_summary": numeric_summary,
            "categorical_summary": categorical_summary,
            "correlations": correlations,
            "findings": findings,
        }
        context["eda_output"] = output

        return AgentResult(
            agent_name=self.name,
            status="completed",
            output=output,
            logs=logs,
        )
