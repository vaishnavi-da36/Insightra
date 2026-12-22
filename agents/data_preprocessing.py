import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agents.base import AgentResult, BaseAgent


class DataPreprocessingAgent(BaseAgent):
    name = "Data Preprocessing Agent"
    step_order = 2

    def _detect_inconsistent_types(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        issues: list[dict[str, Any]] = []
        for col in df.columns:
            series = df[col].dropna()
            if series.empty or not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
                continue
            sample = series.astype(str).str.strip()
            numeric_coerced = pd.to_numeric(sample, errors="coerce")
            numeric_ratio = float(numeric_coerced.notna().mean())
            if 0.6 <= numeric_ratio < 1.0:
                issues.append(
                    {
                        "column": str(col),
                        "issue": "Mixed text and numeric values",
                        "numeric_ratio": round(numeric_ratio * 100, 1),
                        "recommendation": "Standardize non-numeric entries before converting to numeric type.",
                    }
                )
        return issues

    def _detect_outliers(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        outliers: list[dict[str, Any]] = []
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) < 8:
                continue
            q1 = float(series.quantile(0.25))
            q3 = float(series.quantile(0.75))
            iqr = q3 - q1
            if iqr == 0:
                continue
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            count = int(((series < lower) | (series > upper)).sum())
            if count > 0:
                outliers.append(
                    {
                        "column": str(col),
                        "outlier_count": count,
                        "lower_bound": round(lower, 4),
                        "upper_bound": round(upper, 4),
                        "recommendation": "Review extreme values or apply capping before modeling.",
                    }
                )
        return outliers

    def run(self, context: dict[str, Any]) -> AgentResult:
        raw_df: pd.DataFrame | None = context.get("raw_df")
        if raw_df is None:
            return AgentResult(
                agent_name=self.name,
                status="skipped",
                logs=["Skipped because raw dataset was not available."],
                error="Missing input dataset from Data Collection Agent.",
            )

        logs: list[str] = []
        operations: list[dict[str, Any]] = []
        recommendations: list[str] = []

        cleaned_df = raw_df.copy(deep=True)
        original_rows = int(cleaned_df.shape[0])

        # 1. Detect duplicate rows
        duplicate_count = int(cleaned_df.duplicated().sum())
        if duplicate_count > 0:
            cleaned_df = cleaned_df.drop_duplicates().reset_index(drop=True)
            operations.append(
                {
                    "column_name": None,
                    "operation_type": "deduplication",
                    "strategy": "remove_exact_duplicates",
                    "affected_count": duplicate_count,
                    "description": f"Removed {duplicate_count} exact duplicate row(s).",
                }
            )
            logs.append(f"Removed {duplicate_count} exact duplicate row(s).")
        else:
            logs.append("No exact duplicate rows detected.")

        # 2. Detect and handle missing values safely
        total_missing_before = int(cleaned_df.isna().sum().sum())
        missing_by_col: list[dict[str, Any]] = []

        for col in cleaned_df.columns:
            missing_count = int(cleaned_df[col].isna().sum())
            if missing_count == 0:
                continue

            missing_by_col.append({"column": str(col), "missing_count": missing_count})
            missing_ratio = missing_count / max(len(cleaned_df), 1)

            if missing_ratio > 0.6:
                recommendations.append(
                    f"Column '{col}' has {missing_ratio * 100:.1f}% missing values; consider reviewing its relevance."
                )
                operations.append(
                    {
                        "column_name": str(col),
                        "operation_type": "missing_values",
                        "strategy": "flagged_high_missing",
                        "affected_count": missing_count,
                        "description": f"Preserved missing values in '{col}' ({missing_ratio * 100:.1f}% missing).",
                    }
                )
                continue

            if pd.api.types.is_numeric_dtype(cleaned_df[col]):
                median_val = cleaned_df[col].median()
                if pd.notna(median_val):
                    cleaned_df[col] = cleaned_df[col].fillna(median_val)
                    operations.append(
                        {
                            "column_name": str(col),
                            "operation_type": "missing_values",
                            "strategy": "median_imputation",
                            "affected_count": missing_count,
                            "description": f"Filled {missing_count} missing value(s) in '{col}' using median ({round(float(median_val), 4)}).",
                        }
                    )
            else:
                mode_series = cleaned_df[col].mode(dropna=True)
                if not mode_series.empty:
                    fill_value = mode_series.iloc[0]
                    cleaned_df[col] = cleaned_df[col].fillna(fill_value)
                    operations.append(
                        {
                            "column_name": str(col),
                            "operation_type": "missing_values",
                            "strategy": "mode_imputation",
                            "affected_count": missing_count,
                            "description": f"Filled {missing_count} missing value(s) in '{col}' using most frequent value.",
                        }
                    )

        total_missing_after = int(cleaned_df.isna().sum().sum())
        logs.append(f"Missing values: {total_missing_before:,} detected, {total_missing_after:,} remaining.")

        # 3. Detect inconsistent types & outliers (reported without destructive auto-changes)
        type_issues = self._detect_inconsistent_types(cleaned_df)
        for issue in type_issues:
            recommendations.append(f"Column '{issue['column']}': {issue['recommendation']}")
        if type_issues:
            logs.append(f"Detected {len(type_issues)} column(s) with mixed data types.")

        outliers = self._detect_outliers(cleaned_df)
        for item in outliers:
            recommendations.append(
                f"Column '{item['column']}': {item['outlier_count']} potential outlier(s) detected (IQR bounds {item['lower_bound']} to {item['upper_bound']})."
            )
        if outliers:
            logs.append(f"Detected potential outliers in {len(outliers)} numerical column(s).")

        # 4. Save cleaned dataset separately (never overwrite original)
        processed_dir = Path(context["processed_dir"])
        processed_dir.mkdir(parents=True, exist_ok=True)
        cleaned_filename = f"cleaned_{context['session_id']}_{uuid.uuid4().hex[:8]}.csv"
        cleaned_path = processed_dir / cleaned_filename
        cleaned_df.to_csv(cleaned_path, index=False)
        logs.append(f"Saved cleaned dataset separately as '{cleaned_filename}'.")

        context["cleaned_df"] = cleaned_df
        context["cleaned_filename"] = cleaned_filename
        context["preprocessing_operations"] = operations

        output = {
            "original_rows": original_rows,
            "cleaned_rows": int(cleaned_df.shape[0]),
            "column_count": int(cleaned_df.shape[1]),
            "duplicates_removed": duplicate_count,
            "missing_before": total_missing_before,
            "missing_after": total_missing_after,
            "missing_by_column": missing_by_col,
            "inconsistent_types": type_issues,
            "outliers": outliers,
            "recommendations": recommendations,
            "operations_count": len(operations),
            "cleaned_filename": cleaned_filename,
        }

        return AgentResult(
            agent_name=self.name,
            status="completed",
            output=output,
            logs=logs,
        )
