"""EnsembleLab — Tornado Web Server & REST API Entry Point.

Run directly with:
    python app.py
Then open http://localhost:8000 in your browser.
"""

from __future__ import annotations

import asyncio
import csv
import io
import json
import os
import re
import sys
import traceback
import uuid
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd
import tornado.ioloop
import tornado.web

from backend.config import (
    ALGORITHM_CATALOG,
    BASE_DIR,
    DISEASE_CATEGORIES,
    EVALUATION_METRICS,
)
from backend.data_engine import (
    detect_leakage_and_id_columns,
    detect_zero_coded_missing,
    parse_uploaded_file,
    profile_dataset,
    suggest_category,
    suggest_target_column,
)
from backend.explain_engine import build_shap_summary_payload, predict_patient_with_explanation
from backend.ml_engine import run_benchmark_experiment
from backend.storage import (
    _sanitize_for_json,
    delete_dataset,
    delete_experiment,
    get_dataset_meta,
    get_experiment,
    get_settings,
    list_datasets,
    list_experiments,
    load_dataset_df,
    load_model_bundle,
    next_experiment_id,
    reset_workspace,
    save_dataset,
    save_experiment,
    save_model_bundle,
    save_settings,
    utc_now_display,
    utc_now_iso,
    utc_now_short_date,
)

FRONTEND_DIR = BASE_DIR / "frontend"
EXECUTOR = ThreadPoolExecutor(max_workers=2)


class BaseAPIHandler(tornado.web.RequestHandler):
    def set_default_headers(self) -> None:
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.set_header("Cache-Control", "no-store")

    def write_json(self, payload: Any, status: int = 200) -> None:
        self.set_status(status)
        self.write(json.dumps(_sanitize_for_json(payload), ensure_ascii=False))

    def read_json_body(self) -> dict[str, Any]:
        if not self.request.body:
            return {}
        try:
            return json.loads(self.request.body.decode("utf-8"))
        except Exception as exc:
            raise tornado.web.HTTPError(400, f"Invalid JSON payload: {exc}")

    def write_error(self, status_code: int, **kwargs: Any) -> None:
        msg = kwargs.get("reason") or "Request error"
        if "exc_info" in kwargs:
            exc = kwargs["exc_info"][1]
            if isinstance(exc, tornado.web.HTTPError) and exc.log_message:
                msg = exc.log_message
            else:
                msg = str(exc)
        self.set_header("Content-Type", "application/json; charset=utf-8")
        self.set_status(status_code)
        self.finish(json.dumps({"error": msg, "status": status_code}))


class IndexHandler(tornado.web.RequestHandler):
    def get(self) -> None:
        index_path = FRONTEND_DIR / "index.html"
        self.set_header("Content-Type", "text/html; charset=utf-8")
        with open(index_path, "r", encoding="utf-8") as f:
            self.write(f.read())


# ---------------------------------------------------------------------------
# Bootstrap & Settings
# ---------------------------------------------------------------------------

def _summarize_dataset(meta: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": meta["id"],
        "name": meta["name"],
        "category": meta["category"],
        "source": meta["source"],
        "records": meta["records"],
        "features": meta["features"],
        "target_column": meta["target_column"],
        "task_type": meta["task_type"],
        "n_classes": meta["n_classes"],
        "missing_pct": meta["missing_pct"],
        "rows_missing_pct": meta.get("rows_missing_pct", meta["missing_pct"]),
        "duplicate_rows": meta.get("duplicate_rows", 0),
        "is_imbalanced": meta.get("is_imbalanced", False),
        "balance_summary": meta.get("balance_summary", ""),
        "status": meta.get("status", "Available"),
        "created_at": meta.get("created_at", ""),
    }


def _summarize_experiment(exp: dict[str, Any]) -> dict[str, Any]:
    summary = exp.get("results", {}).get("summary", {}) if exp.get("results") else {}
    protocol = exp.get("results", {}).get("protocol", {}) if exp.get("results") else {}
    return {
        "id": exp["id"],
        "name": exp["name"],
        "dataset_id": exp["dataset_id"],
        "dataset_name": exp["dataset_name"],
        "dataset_category": exp.get("dataset_category", "Other"),
        "status": exp["status"],
        "progress": exp.get("progress", 0),
        "progress_step": exp.get("progress_step", 0),
        "progress_message": exp.get("progress_message", ""),
        "error": exp.get("error"),
        "created_at": exp.get("created_at", ""),
        "created_display": exp.get("created_display", ""),
        "created_short": exp.get("created_short", ""),
        "created_by": exp.get("created_by", ""),
        "models_count": len(exp.get("config", {}).get("algorithms", [])),
        "best_model_name": summary.get("best_model_name"),
        "best_model_family": summary.get("best_model_family"),
        "best_f1": summary.get("best_f1"),
        "best_accuracy": summary.get("best_accuracy"),
        "best_roc_auc": summary.get("best_roc_auc"),
        "fastest_time_s": summary.get("fastest_time_s"),
        "primary_metric": exp.get("config", {}).get("primary_metric", "f1"),
        "cv_folds": protocol.get("cv_folds", exp.get("config", {}).get("cv_folds", 5)),
        "cv_repeats": protocol.get("cv_repeats", exp.get("config", {}).get("cv_repeats", 2)),
        "random_seed": exp.get("config", {}).get("random_seed", 42),
    }


def _compute_cross_dataset_analytics(experiments: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute cross-dataset & disease-category performance rollups for Analytics & Overview."""
    completed = [e for e in experiments if e.get("status") == "Completed" and e.get("results")]

    # Best F1 per dataset (most recent completed experiment per dataset)
    by_dataset: dict[str, dict[str, Any]] = {}
    for exp in completed:
        ds_id = exp["dataset_id"]
        if ds_id not in by_dataset:
            s = exp["results"]["summary"]
            by_dataset[ds_id] = {
                "dataset_id": ds_id,
                "dataset_name": exp["dataset_name"],
                "category": exp.get("dataset_category", "Other"),
                "experiment_id": exp["id"],
                "best_model": s.get("best_model_name"),
                "best_family": s.get("best_model_family"),
                "best_f1": s.get("best_f1", 0.0),
                "best_accuracy": s.get("best_accuracy", 0.0),
                "best_roc_auc": s.get("best_roc_auc", 0.0),
            }

    # Mean best F1 by disease category
    cat_groups: dict[str, list[float]] = {}
    for item in by_dataset.values():
        cat_groups.setdefault(item["category"], []).append(item["best_f1"] or 0.0)

    by_category = [
        {
            "category": cat,
            "count": len(vals),
            "mean_f1": round(sum(vals) / len(vals), 4),
        }
        for cat, vals in sorted(cat_groups.items(), key=lambda kv: -sum(kv[1]) / len(kv[1]))
    ]

    # Cumulative family wins across completed experiments
    family_wins: dict[str, int] = {"Bagging": 0, "Boosting": 0, "Stacking": 0, "Baseline": 0}
    for exp in completed:
        for m in exp["results"].get("models", []):
            fam = m.get("family", "Other")
            family_wins[fam] = family_wins.get(fam, 0) + int(m.get("metric_wins", 0))

    return {
        "by_dataset": list(by_dataset.values()),
        "by_category": by_category,
        "family_wins": family_wins,
    }


class BootstrapHandler(BaseAPIHandler):
    def get(self) -> None:
        datasets = list_datasets()
        experiments = list_experiments()
        self.write_json({
            "settings": get_settings(),
            "algorithms": ALGORITHM_CATALOG,
            "metrics": EVALUATION_METRICS,
            "categories": DISEASE_CATEGORIES,
            "datasets": [_summarize_dataset(d) for d in datasets],
            "experiments": [_summarize_experiment(e) for e in experiments],
            "analytics_rollup": _compute_cross_dataset_analytics(experiments),
        })


class SettingsHandler(BaseAPIHandler):
    def get(self) -> None:
        self.write_json(get_settings())

    def put(self) -> None:
        body = self.read_json_body()
        updated = save_settings(body)
        self.write_json(updated)


class WorkspaceResetHandler(BaseAPIHandler):
    def post(self) -> None:
        reset_workspace()
        self.write_json({"ok": True, "message": "Workspace datasets and experiments cleared."})


# ---------------------------------------------------------------------------
# Datasets: Preview, Upload, List, Detail, Update, Delete
# ---------------------------------------------------------------------------

def _make_dataset_slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:36]
    short_uid = uuid.uuid4().hex[:6]
    return f"{slug or 'dataset'}_{short_uid}"


def _clean_default_name(filename: str) -> str:
    stem = Path(filename).stem
    stem = re.sub(r"[+_]+", " ", stem).strip()
    stem = re.sub(r"\s+", " ", stem)
    return stem.title() if stem.islower() else stem


class DatasetPreviewHandler(BaseAPIHandler):
    def post(self) -> None:
        files = self.request.files.get("file")
        if not files:
            self.write_json({"error": "No file attached."}, status=400)
            return

        file_obj = files[0]
        filename = file_obj["filename"]
        raw_bytes = file_obj["body"]
        zip_member = self.get_body_argument("zip_member", default="").strip() or None
        has_header = self.get_body_argument("has_header", default="auto").strip() or "auto"

        try:
            df, parse_info = parse_uploaded_file(filename, raw_bytes, zip_member=zip_member, has_header=has_header)
        except Exception as exc:
            self.write_json({"error": f"Failed to parse file: {exc}"}, status=400)
            return

        suggested_target = suggest_target_column(df)
        suggested_cat = suggest_category(filename + " " + parse_info.get("source_file", ""), df.columns.tolist())
        leakage = detect_leakage_and_id_columns(df, suggested_target)
        zero_missing = detect_zero_coded_missing(df, suggested_target)

        # Target value preview
        y_vals = df[suggested_target].dropna().value_counts().head(10)
        target_preview = [{"label": str(k), "count": int(v)} for k, v in y_vals.items()]
        can_binarize = bool(pd.api.types.is_numeric_dtype(df[suggested_target]) and df[suggested_target].nunique(dropna=True) > 2)

        preview_rows = df.head(8).where(pd.notna(df.head(8)), None).to_dict(orient="records")
        self.write_json({
            "filename": filename,
            "suggested_name": _clean_default_name(filename),
            "suggested_category": suggested_cat,
            "suggested_target": suggested_target,
            "can_binarize": can_binarize,
            "parse_info": parse_info,
            "records": int(len(df)),
            "total_columns": int(len(df.columns)),
            "columns": df.columns.tolist(),
            "missing_cells": int(df.isna().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "leakage_warnings": leakage,
            "zero_missing_warnings": zero_missing,
            "target_preview": target_preview,
            "preview_rows": preview_rows,
        })


class DatasetUploadHandler(BaseAPIHandler):
    def post(self) -> None:
        files = self.request.files.get("file")
        if not files:
            self.write_json({"error": "No file attached."}, status=400)
            return

        file_obj = files[0]
        filename = file_obj["filename"]
        raw_bytes = file_obj["body"]

        name = self.get_body_argument("name", default="").strip() or _clean_default_name(filename)
        category = self.get_body_argument("category", default="").strip() or "Other"
        source = self.get_body_argument("source", default="").strip() or "Uploaded CSV"
        description = self.get_body_argument("description", default="").strip()
        target_col = self.get_body_argument("target_column", default="").strip()
        zip_member = self.get_body_argument("zip_member", default="").strip() or None
        has_header = self.get_body_argument("has_header", default="auto").strip() or "auto"
        binarize_target = self.get_body_argument("binarize_target", default="false").lower() == "true"
        drop_cols_raw = self.get_body_argument("drop_columns", default="[]")

        try:
            drop_columns = json.loads(drop_cols_raw) if drop_cols_raw else []
            if not isinstance(drop_columns, list):
                drop_columns = []
        except Exception:
            drop_columns = []

        try:
            df, parse_info = parse_uploaded_file(filename, raw_bytes, zip_member=zip_member, has_header=has_header)
        except Exception as exc:
            self.write_json({"error": f"Failed to parse uploaded file: {exc}"}, status=400)
            return

        if not target_col or target_col not in df.columns:
            target_col = suggest_target_column(df)

        if category not in DISEASE_CATEGORIES:
            category = suggest_category(filename, df.columns.tolist())

        dataset_id = _make_dataset_slug(name)
        meta = profile_dataset(
            df=df,
            dataset_id=dataset_id,
            name=name,
            category=category,
            source=source,
            target_col=target_col,
            drop_columns=drop_columns,
            binarize_target=binarize_target,
            description=description,
            created_at=utc_now_iso(),
        )
        meta["original_filename"] = filename
        meta["parse_info"] = parse_info
        save_dataset(dataset_id, df, meta)
        self.write_json(meta, status=201)


class DatasetListHandler(BaseAPIHandler):
    def get(self) -> None:
        self.write_json([_summarize_dataset(d) for d in list_datasets()])


class DatasetDetailHandler(BaseAPIHandler):
    def get(self, dataset_id: str) -> None:
        meta = get_dataset_meta(dataset_id)
        if not meta:
            self.write_json({"error": "Dataset not found."}, status=404)
            return
        self.write_json(meta)

    def put(self, dataset_id: str) -> None:
        meta = get_dataset_meta(dataset_id)
        if not meta:
            self.write_json({"error": "Dataset not found."}, status=404)
            return
        body = self.read_json_body()
        df = load_dataset_df(dataset_id)

        target_col = body.get("target_column", meta["target_column"])
        if target_col not in df.columns:
            self.write_json({"error": f"Column '{target_col}' not found in dataset."}, status=400)
            return

        updated = profile_dataset(
            df=df,
            dataset_id=dataset_id,
            name=body.get("name", meta["name"]),
            category=body.get("category", meta["category"]),
            source=body.get("source", meta["source"]),
            target_col=target_col,
            drop_columns=body.get("drop_columns", meta.get("drop_columns", [])),
            binarize_target=bool(body.get("binarize_target", meta.get("binarize_target", False))),
            description=body.get("description", meta.get("description", "")),
            created_at=meta.get("created_at", utc_now_iso()),
        )
        updated["original_filename"] = meta.get("original_filename", "")
        updated["parse_info"] = meta.get("parse_info", {})
        save_dataset(dataset_id, df, updated)
        self.write_json(updated)

    def delete(self, dataset_id: str) -> None:
        ok = delete_dataset(dataset_id)
        if not ok:
            self.write_json({"error": "Dataset not found."}, status=404)
            return
        self.write_json({"ok": True, "id": dataset_id})


# ---------------------------------------------------------------------------
# Experiments: Run, List, Detail, Delete, Export, SHAP, Predict
# ---------------------------------------------------------------------------

def _execute_experiment_background(exp_id: str, dataset_id: str, config: dict[str, Any]) -> None:
    """Worker function executed inside ThreadPoolExecutor."""
    def _update_progress(pct: int, step: int, msg: str) -> None:
        exp = get_experiment(exp_id)
        if not exp:
            return
        exp["progress"] = pct
        exp["progress_step"] = step
        exp["progress_message"] = msg
        save_experiment(exp_id, exp)

    try:
        meta = get_dataset_meta(dataset_id)
        if not meta:
            raise ValueError("Selected dataset no longer exists.")
        df = load_dataset_df(dataset_id)

        results_payload, model_bundle = run_benchmark_experiment(
            df=df,
            dataset_meta=meta,
            config=config,
            progress_cb=_update_progress,
        )
        save_model_bundle(exp_id, model_bundle)

        exp = get_experiment(exp_id) or {}
        exp["status"] = "Completed"
        exp["progress"] = 100
        exp["progress_step"] = 4
        exp["progress_message"] = "Completed — all models evaluated and saved."
        exp["completed_at"] = utc_now_iso()
        exp["results"] = results_payload
        exp["error"] = None
        save_experiment(exp_id, exp)
    except Exception as exc:
        exp = get_experiment(exp_id) or {}
        exp["status"] = "Failed"
        exp["progress_message"] = f"Failed: {exc}"
        exp["error"] = str(exc)
        exp["traceback"] = traceback.format_exc()
        save_experiment(exp_id, exp)


class ExperimentRunHandler(BaseAPIHandler):
    def post(self) -> None:
        body = self.read_json_body()
        dataset_id = str(body.get("dataset_id", "")).strip()
        if not dataset_id:
            self.write_json({"error": "Please select an uploaded dataset first."}, status=400)
            return

        meta = get_dataset_meta(dataset_id)
        if not meta:
            self.write_json({"error": "Dataset not found."}, status=404)
            return

        settings = get_settings()
        algorithms = body.get("algorithms") or [a["id"] for a in ALGORITHM_CATALOG if a.get("default_selected")]
        if not algorithms:
            self.write_json({"error": "Select at least one algorithm."}, status=400)
            return

        exp_id = next_experiment_id()
        exp_name = str(body.get("name", "")).strip() or f"{meta['name']} · Ensemble benchmark"

        config = {
            "algorithms": algorithms,
            "test_size": float(body.get("test_size", settings.get("default_test_size", 0.20))),
            "cv_folds": int(body.get("cv_folds", settings.get("default_cv_folds", 5))),
            "cv_repeats": int(body.get("cv_repeats", settings.get("default_cv_repeats", 2))),
            "random_seed": int(body.get("random_seed", settings.get("default_seed", 42))),
            "primary_metric": str(body.get("primary_metric", "f1")),
            "metrics": body.get("metrics") or [m["id"] for m in EVALUATION_METRICS],
            "enable_tuning": bool(body.get("enable_tuning", False)),
            "search_strategy": str(body.get("search_strategy", "grid")),
            "imbalance_strategy": str(body.get("imbalance_strategy", settings.get("default_imbalance_strategy", "balanced"))),
            "remove_duplicates": bool(body.get("remove_duplicates", True)),
            "treat_zeros_as_missing": bool(body.get("treat_zeros_as_missing", False)),
        }

        record = {
            "id": exp_id,
            "name": exp_name,
            "dataset_id": dataset_id,
            "dataset_name": meta["name"],
            "dataset_category": meta["category"],
            "dataset_source": meta["source"],
            "dataset_records": meta["records"],
            "dataset_features": meta["features"],
            "dataset_target": meta["target_column"],
            "dataset_balance": meta.get("balance_summary", ""),
            "dataset_class_dist": meta.get("class_distribution", []),
            "status": "Running",
            "progress": 2,
            "progress_step": 1,
            "progress_message": "Queued — initializing leakage-free pipeline...",
            "created_at": utc_now_iso(),
            "created_display": utc_now_display(),
            "created_short": utc_now_short_date(),
            "created_by": settings.get("researcher_name", "EnsembleLab Team"),
            "config": config,
            "results": None,
            "error": None,
        }
        save_experiment(exp_id, record)

        EXECUTOR.submit(_execute_experiment_background, exp_id, dataset_id, config)
        self.write_json(record, status=202)


class ExperimentListHandler(BaseAPIHandler):
    def get(self) -> None:
        self.write_json([_summarize_experiment(e) for e in list_experiments()])


class ExperimentDetailHandler(BaseAPIHandler):
    def get(self, exp_id: str) -> None:
        exp = get_experiment(exp_id)
        if not exp:
            self.write_json({"error": "Experiment not found."}, status=404)
            return
        self.write_json(exp)

    def delete(self, exp_id: str) -> None:
        ok = delete_experiment(exp_id)
        if not ok:
            self.write_json({"error": "Experiment not found."}, status=404)
            return
        self.write_json({"ok": True, "id": exp_id})


class ExperimentExportHandler(tornado.web.RequestHandler):
    def get(self, exp_id: str) -> None:
        exp = get_experiment(exp_id)
        if not exp or not exp.get("results"):
            self.set_status(404)
            self.write("Experiment results not found.")
            return
        fmt = self.get_query_argument("format", default="csv").lower()
        if fmt == "json":
            self.set_header("Content-Type", "application/json; charset=utf-8")
            self.set_header("Content-Disposition", f'attachment; filename="{exp_id}_results.json"')
            self.write(json.dumps(_sanitize_for_json(exp), indent=2, ensure_ascii=False))
            return

        # CSV comparison table export
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "Rank", "Model", "Family",
            "Test_Accuracy", "Test_Precision", "Test_Recall", "Test_F1", "Test_ROC_AUC", "Test_AUPRC",
            "CV_F1_Mean", "CV_F1_Std", "CV_ROC_AUC_Mean", "CV_ROC_AUC_Std",
            "RPI_Score", "Metric_Wins", "Train_Time_s"
        ])
        for rank, m in enumerate(exp["results"]["models"], start=1):
            tm = m["test_metrics"]
            cm = m["cv_metrics"]
            writer.writerow([
                rank, m["model_name"], m["family"],
                tm["accuracy"], tm["precision"], tm["recall"], tm["f1"], tm["roc_auc"], tm["auprc"],
                cm["f1"]["mean"], cm["f1"]["std"], cm["roc_auc"]["mean"], cm["roc_auc"]["std"],
                m.get("rpi_score", ""), m.get("metric_wins", 0), m["train_time_s"]
            ])
        self.set_header("Content-Type", "text/csv; charset=utf-8")
        self.set_header("Content-Disposition", f'attachment; filename="{exp_id}_comparison.csv"')
        self.write(buf.getvalue())


class ExperimentShapHandler(BaseAPIHandler):
    async def get(self, exp_id: str, model_id: str) -> None:
        exp = get_experiment(exp_id)
        if not exp or not exp.get("results"):
            self.write_json({"error": "Experiment not found or not completed."}, status=404)
            return

        cached = exp["results"].get("shap_summaries", {}).get(model_id)
        if cached:
            self.write_json(cached)
            return

        bundle = load_model_bundle(exp_id)
        if not bundle or model_id not in bundle.get("models", {}):
            self.write_json({"error": "Saved model artifact not found for SHAP computation."}, status=404)
            return

        loop = asyncio.get_running_loop()

        def _calc() -> dict[str, Any]:
            summary = build_shap_summary_payload(
                pipeline=bundle["models"][model_id]["pipeline"],
                X_test=bundle["X_test_sample"],
                X_train=bundle["X_background"],
                numeric_cols=bundle["numeric_cols"],
                categorical_cols=bundle["categorical_cols"],
                max_samples=45,
                top_k=8,
                random_state=int(exp.get("config", {}).get("random_seed", 42)),
            )
            # Cache into experiment record
            fresh = get_experiment(exp_id)
            if fresh and fresh.get("results"):
                fresh["results"].setdefault("shap_summaries", {})[model_id] = summary
                save_experiment(exp_id, fresh)
            return summary

        result = await loop.run_in_executor(EXECUTOR, _calc)
        self.write_json(result)


class ExperimentPredictHandler(BaseAPIHandler):
    async def post(self, exp_id: str) -> None:
        exp = get_experiment(exp_id)
        if not exp or exp.get("status") != "Completed":
            self.write_json({"error": "Select a completed experiment to predict patient risk."}, status=404)
            return
        bundle = load_model_bundle(exp_id)
        if not bundle:
            self.write_json({"error": "Saved model bundle not available for this experiment."}, status=404)
            return

        body = self.read_json_body()
        patient_input = body.get("patient", {})
        threshold = float(body.get("threshold", 0.50))
        model_id = body.get("model_id") or None

        loop = asyncio.get_running_loop()
        result = await loop.run_in_executor(
            EXECUTOR,
            predict_patient_with_explanation,
            bundle,
            patient_input,
            threshold,
            model_id,
        )
        self.write_json(result)


# ---------------------------------------------------------------------------
# Tornado Application Factory
# ---------------------------------------------------------------------------

def make_app() -> tornado.web.Application:
    return tornado.web.Application(
        [
            (r"/", IndexHandler),
            (r"/api/bootstrap", BootstrapHandler),
            (r"/api/settings", SettingsHandler),
            (r"/api/workspace/reset", WorkspaceResetHandler),
            (r"/api/datasets/preview", DatasetPreviewHandler),
            (r"/api/datasets/upload", DatasetUploadHandler),
            (r"/api/datasets", DatasetListHandler),
            (r"/api/datasets/([^/]+)", DatasetDetailHandler),
            (r"/api/experiments/run", ExperimentRunHandler),
            (r"/api/experiments", ExperimentListHandler),
            (r"/api/experiments/([^/]+)/export", ExperimentExportHandler),
            (r"/api/experiments/([^/]+)/shap/([^/]+)", ExperimentShapHandler),
            (r"/api/experiments/([^/]+)/predict", ExperimentPredictHandler),
            (r"/api/experiments/([^/]+)", ExperimentDetailHandler),
            (r"/static/(.*)", tornado.web.StaticFileHandler, {"path": str(FRONTEND_DIR)}),
        ],
        debug=False,
        max_buffer_size=500 * 1024 * 1024,  # allow up to 500MB upload buffer
    )


async def _serve(host: str, preferred_port: int, open_browser: bool = False) -> None:
    app = make_app()
    bound_port = None
    for candidate in range(preferred_port, preferred_port + 11):
        try:
            app.listen(candidate, address=host)
            bound_port = candidate
            break
        except OSError:
            continue
    if bound_port is None:
        raise RuntimeError(f"Could not bind to any port in range {preferred_port}-{preferred_port + 10}.")

    url = f"http://{host}:{bound_port}"
    print(f"\n==========================================", flush=True)
    print(f"  EnsembleLab is running at: {url}", flush=True)
    print(f"  Press Ctrl+C to stop the server.", flush=True)
    print(f"==========================================\n", flush=True)
    if open_browser:
        webbrowser.open(url)
    await asyncio.Event().wait()


def main() -> None:
    port = int(os.environ.get("PORT", "8000"))
    host = os.environ.get("HOST", "127.0.0.1")
    open_browser = ("--open" in sys.argv) or (os.environ.get("OPEN_BROWSER", "") == "1")
    try:
        asyncio.run(_serve(host, port, open_browser=open_browser))
    except KeyboardInterrupt:
        print("\nEnsembleLab stopped.", flush=True)


if __name__ == "__main__":
    main()
