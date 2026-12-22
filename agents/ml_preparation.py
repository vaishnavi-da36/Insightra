from typing import Any

import numpy as np
import pandas as pd

from agents.base import AgentResult, BaseAgent


class MLPreparationAgent(BaseAgent):
    name = "Machine Learning Preparation Agent"
    step_order = 4

    def run(self, context: dict[str, Any]) -> AgentResult:
        df: pd.DataFrame | None = context.get("cleaned_df")
        if df is None:
            df = context.get("raw_df")
        if df is None:
            return AgentResult(
                agent_name=self.name,
                status="skipped",
                logs=["Skipped because no dataset was available for readiness evaluation."],
                error="Missing input dataset.",
            )

        logs: list[str] = []
        row_count, col_count = df.shape

        if row_count < 20 or col_count < 2:
            reason = (
                f"Dataset has only {row_count} row(s) and {col_count} column(s). "
                "At least 20 rows and 2 columns are recommended for reliable modeling."
            )
            logs.append(reason)
            output = {
                "suitable_for_prediction": False,
                "reason": reason,
                "candidate_targets": [],
                "learning_modes": [],
                "recommendations": [],
            }
            context["ml_prep_output"] = output
            return AgentResult(agent_name=self.name, status="completed", output=output, logs=logs)

        numeric_cols = set(df.select_dtypes(include=[np.number]).columns)
        candidate_targets: list[dict[str, Any]] = []

        for col in df.columns:
            series = df[col].dropna()
            nunique = int(series.nunique())
            lower_name = str(col).lower()

            # Skip obvious identifiers
            if lower_name in {"id", "uuid"} or lower_name.endswith("_id"):
                continue
            if nunique <= 1:
                continue

            if col in numeric_cols and nunique > 10:
                candidate_targets.append(
                    {
                        "column": str(col),
                        "target_type": "Numerical",
                        "problem_type": "Regression",
                        "unique_values": nunique,
                        "reason": "Continuous numeric values suitable for predicting quantities.",
                    }
                )
            elif 2 <= nunique <= 10:
                problem = "Binary Classification" if nunique == 2 else "Multi-class Classification"
                candidate_targets.append(
                    {
                        "column": str(col),
                        "target_type": "Categorical",
                        "problem_type": problem,
                        "unique_values": nunique,
                        "reason": f"Contains {nunique} distinct classes suitable for category prediction.",
                    }
                )

        learning_modes: list[str] = []
        recommendations: list[dict[str, str]] = []

        has_classification = any("Classification" in t["problem_type"] for t in candidate_targets)
        has_regression = any(t["problem_type"] == "Regression" for t in candidate_targets)

        if has_classification:
            learning_modes.append("Supervised Learning (Classification)")
            recommendations.append(
                {
                    "algorithm": "Logistic Regression",
                    "category": "Classification",
                    "reason": "Fast, interpretable baseline for binary or multi-class categorical targets.",
                }
            )
            recommendations.append(
                {
                    "algorithm": "Decision Tree / Random Forest Classifier",
                    "category": "Classification",
                    "reason": "Handles non-linear relationships and mixed feature scales effectively.",
                }
            )

        if has_regression:
            learning_modes.append("Supervised Learning (Regression)")
            recommendations.append(
                {
                    "algorithm": "Linear Regression",
                    "category": "Regression",
                    "reason": "Interpretable baseline for estimating continuous numerical outcomes.",
                }
            )
            recommendations.append(
                {
                    "algorithm": "Random Forest Regressor",
                    "category": "Regression",
                    "reason": "Captures complex interactions and is resilient to moderate outliers.",
                }
            )

        if len(numeric_cols) >= 2:
            learning_modes.append("Unsupervised Learning (Clustering)")
            recommendations.append(
                {
                    "algorithm": "K-Means Clustering",
                    "category": "Clustering",
                    "reason": f"Suitable for segmenting records across {len(numeric_cols)} numerical features.",
                }
            )

        suitable = bool(candidate_targets or len(numeric_cols) >= 2)
        logs.append(f"Identified {len(candidate_targets)} candidate target column(s).")
        logs.append(f"Prepared {len(recommendations)} algorithm recommendation(s).")

        output = {
            "suitable_for_prediction": suitable,
            "reason": (
                "Dataset meets basic size and feature requirements for modeling preparation."
                if suitable
                else "No suitable target columns or sufficient numerical features were found."
            ),
            "candidate_targets": candidate_targets[:8],
            "learning_modes": learning_modes,
            "recommendations": recommendations,
        }
        context["ml_prep_output"] = output

        return AgentResult(
            agent_name=self.name,
            status="completed",
            output=output,
            logs=logs,
        )
