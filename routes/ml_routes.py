import json
from pathlib import Path

from flask import Blueprint, abort, current_app, flash, redirect, render_template, request, session, url_for

from core.auth import login_required, validate_csrf
from core.database import get_db
from core.ml_engine import (
    delete_user_model,
    inspect_dataset_for_ml,
    load_dataset_dataframe,
    make_prediction,
    train_and_compare,
)

ml_bp = Blueprint("ml", __name__, url_prefix="/ml")


@ml_bp.route("/")
@login_required
def list_models():
    user_id = session["user_id"]
    db = get_db()
    models = db.execute(
        """
        SELECT m.id, m.dataset_id, m.algorithm, m.task_type, m.target_column,
               m.metrics_json, m.is_best, m.trained_at, d.original_filename
        FROM trained_models m
        JOIN datasets d ON d.id = m.dataset_id
        WHERE m.user_id = ?
        ORDER BY m.trained_at DESC, m.is_best DESC
        """,
        (user_id,),
    ).fetchall()

    parsed_models = [
        {
            "id": row["id"],
            "dataset_id": row["dataset_id"],
            "original_filename": row["original_filename"],
            "algorithm": row["algorithm"],
            "task_type": row["task_type"],
            "target_column": row["target_column"],
            "metrics": json.loads(row["metrics_json"]),
            "is_best": bool(row["is_best"]),
            "trained_at": row["trained_at"],
        }
        for row in models
    ]

    datasets = db.execute(
        "SELECT id, original_filename FROM datasets WHERE user_id = ? ORDER BY uploaded_at DESC",
        (user_id,),
    ).fetchall()

    predictions = db.execute(
        """
        SELECT p.id, p.prediction_result, p.created_at, m.algorithm, d.original_filename
        FROM prediction_history p
        JOIN trained_models m ON m.id = p.model_id
        JOIN datasets d ON d.id = p.dataset_id
        WHERE p.user_id = ?
        ORDER BY p.created_at DESC
        LIMIT 10
        """,
        (user_id,),
    ).fetchall()

    return render_template(
        "ml/list.html",
        models=parsed_models,
        datasets=datasets,
        predictions=predictions,
    )


@ml_bp.route("/train/<int:dataset_id>", methods=["GET", "POST"])
@login_required
def train(dataset_id: int):
    user_id = session["user_id"]
    db = get_db()
    dataset = db.execute(
        "SELECT id, user_id, original_filename, stored_filename, file_extension FROM datasets WHERE id = ?",
        (dataset_id,),
    ).fetchone()
    if not dataset:
        abort(404)
    if dataset["user_id"] != user_id:
        abort(403)

    if request.method == "POST":
        validate_csrf()
        task_type = request.form.get("task_type", "auto")
        target_column = request.form.get("target_column", "").strip() or None
        n_clusters = request.form.get("n_clusters", "3")

        try:
            n_clusters_int = int(n_clusters)
        except ValueError:
            n_clusters_int = 3

        try:
            results = train_and_compare(
                user_id=user_id,
                dataset_id=dataset_id,
                task_type=task_type,
                target_column=target_column,
                n_clusters=n_clusters_int,
            )
        except ValueError as err:
            flash(str(err), "danger")
            return redirect(url_for("ml.train", dataset_id=dataset_id))
        except Exception:
            flash("Model training could not be completed for this configuration.", "danger")
            return redirect(url_for("ml.train", dataset_id=dataset_id))

        best = next((r for r in results if r["is_best"]), results[0])
        flash(f"Trained {len(results)} model(s). Top performer: {best['algorithm']}.", "success")
        return redirect(url_for("ml.detail", model_id=best["id"]))

    file_path = Path(current_app.config["UPLOAD_FOLDER"]) / dataset["stored_filename"]
    try:
        df = load_dataset_dataframe(file_path, dataset["file_extension"])
        info = inspect_dataset_for_ml(df)
    except Exception:
        flash("Unable to inspect this dataset for modeling.", "danger")
        return redirect(url_for("datasets.detail", dataset_id=dataset_id))

    return render_template("ml/train.html", dataset=dataset, info=info)


@ml_bp.route("/models/<int:model_id>")
@login_required
def detail(model_id: int):
    user_id = session["user_id"]
    db = get_db()
    model_row = db.execute(
        """
        SELECT m.id, m.user_id, m.dataset_id, m.algorithm, m.task_type,
               m.target_column, m.features_json, m.metrics_json, m.is_best,
               m.trained_at, d.original_filename
        FROM trained_models m
        JOIN datasets d ON d.id = m.dataset_id
        WHERE m.id = ?
        """,
        (model_id,),
    ).fetchone()
    if not model_row:
        abort(404)
    if model_row["user_id"] != user_id:
        abort(403)

    features = json.loads(model_row["features_json"])
    metrics = json.loads(model_row["metrics_json"])

    history_rows = db.execute(
        """
        SELECT id, inputs_json, prediction_result, created_at
        FROM prediction_history
        WHERE model_id = ? AND user_id = ?
        ORDER BY created_at DESC
        LIMIT 10
        """,
        (model_id, user_id),
    ).fetchall()

    predictions = [
        {
            "id": r["id"],
            "inputs": json.loads(r["inputs_json"]),
            "result": r["prediction_result"],
            "created_at": r["created_at"],
        }
        for r in history_rows
    ]

    return render_template(
        "ml/detail.html",
        model=model_row,
        features=features,
        metrics=metrics,
        predictions=predictions,
    )


@ml_bp.route("/models/<int:model_id>/predict", methods=["POST"])
@login_required
def predict(model_id: int):
    validate_csrf()
    user_id = session["user_id"]
    raw_inputs = {k: v for k, v in request.form.items() if k != "csrf_token"}
    try:
        result = make_prediction(user_id, model_id, raw_inputs)
    except LookupError:
        abort(404)
    except PermissionError:
        abort(403)
    except ValueError as err:
        flash(str(err), "danger")
        return redirect(url_for("ml.detail", model_id=model_id))
    except Exception:
        flash("Could not generate a prediction with the provided values.", "danger")
        return redirect(url_for("ml.detail", model_id=model_id))

    flash(f"Prediction result: {result} (estimate based on historical patterns).", "success")
    return redirect(url_for("ml.detail", model_id=model_id))


@ml_bp.route("/models/<int:model_id>/delete", methods=["POST"])
@login_required
def delete(model_id: int):
    validate_csrf()
    user_id = session["user_id"]
    if not delete_user_model(user_id, model_id):
        abort(404)
    flash("Model removed from your workspace.", "success")
    return redirect(url_for("ml.list_models"))
