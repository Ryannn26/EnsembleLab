"""File-backed persistence layer for EnsembleLab datasets, experiments, models, and settings."""

from __future__ import annotations

import json
import math
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from backend.config import (
    DATASETS_DIR,
    DEFAULT_SETTINGS,
    EXPERIMENTS_DIR,
    MODELS_DIR,
    SETTINGS_FILE,
)

_LOCK = threading.RLock()


def _sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy/pandas/NaN/Inf objects into valid JSON values."""
    if obj is None:
        return None
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(obj, (str, Path)):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_sanitize_for_json(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return [_sanitize_for_json(x) for x in obj.tolist()]
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return str(obj)


def write_json(path: Path, data: Any) -> None:
    with _LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(_sanitize_for_json(data), f, indent=2, ensure_ascii=False)
        tmp.replace(path)


def read_json(path: Path, default: Any = None) -> Any:
    with _LOCK:
        if not path.exists():
            return default
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_now_display() -> str:
    return datetime.now(timezone.utc).strftime("%d %b %Y, %H:%M UTC")


def utc_now_short_date() -> str:
    return datetime.now(timezone.utc).strftime("%d %b %Y")


# ---------------------------------------------------------------------------
# Workspace Settings
# ---------------------------------------------------------------------------

def get_settings() -> dict[str, Any]:
    saved = read_json(SETTINGS_FILE, {})
    merged = dict(DEFAULT_SETTINGS)
    if isinstance(saved, dict):
        merged.update(saved)
    return merged


def save_settings(updates: dict[str, Any]) -> dict[str, Any]:
    current = get_settings()
    current.update({k: v for k, v in updates.items() if k in DEFAULT_SETTINGS})
    write_json(SETTINGS_FILE, current)
    return current


# ---------------------------------------------------------------------------
# Dataset Storage
# ---------------------------------------------------------------------------

def _dataset_meta_path(dataset_id: str) -> Path:
    return DATASETS_DIR / f"{dataset_id}.meta.json"


def _dataset_csv_path(dataset_id: str) -> Path:
    return DATASETS_DIR / f"{dataset_id}.csv"


def list_datasets() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for meta_file in sorted(DATASETS_DIR.glob("*.meta.json")):
        meta = read_json(meta_file)
        if meta:
            items.append(meta)
    items.sort(key=lambda d: d.get("created_at", ""), reverse=True)
    return items


def get_dataset_meta(dataset_id: str) -> dict[str, Any] | None:
    return read_json(_dataset_meta_path(dataset_id))


def load_dataset_df(dataset_id: str) -> pd.DataFrame:
    csv_path = _dataset_csv_path(dataset_id)
    if not csv_path.exists():
        raise FileNotFoundError(f"Dataset '{dataset_id}' not found.")
    return pd.read_csv(csv_path, keep_default_na=True)


def save_dataset(dataset_id: str, df: pd.DataFrame, meta: dict[str, Any]) -> dict[str, Any]:
    with _LOCK:
        df.to_csv(_dataset_csv_path(dataset_id), index=False)
        write_json(_dataset_meta_path(dataset_id), meta)
        return meta


def delete_dataset(dataset_id: str) -> bool:
    with _LOCK:
        existed = False
        for p in (_dataset_meta_path(dataset_id), _dataset_csv_path(dataset_id)):
            if p.exists():
                p.unlink()
                existed = True
        return existed


# ---------------------------------------------------------------------------
# Experiment & Trained Model Artifact Storage
# ---------------------------------------------------------------------------

def _experiment_path(exp_id: str) -> Path:
    return EXPERIMENTS_DIR / f"{exp_id}.json"


def _model_bundle_path(exp_id: str) -> Path:
    return MODELS_DIR / f"{exp_id}.joblib"


def next_experiment_id() -> str:
    with _LOCK:
        existing_nums = []
        for f in EXPERIMENTS_DIR.glob("EXP-*.json"):
            try:
                existing_nums.append(int(f.stem.replace("EXP-", "")))
            except ValueError:
                pass
        nxt = max(existing_nums, default=0) + 1
        return f"EXP-{nxt:03d}"


def list_experiments() -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for f in EXPERIMENTS_DIR.glob("EXP-*.json"):
        data = read_json(f)
        if data:
            items.append(data)
    items.sort(key=lambda e: e.get("created_at", ""), reverse=True)
    return items


def get_experiment(exp_id: str) -> dict[str, Any] | None:
    return read_json(_experiment_path(exp_id))


def save_experiment(exp_id: str, data: dict[str, Any]) -> dict[str, Any]:
    write_json(_experiment_path(exp_id), data)
    return data


def delete_experiment(exp_id: str) -> bool:
    with _LOCK:
        existed = False
        for p in (_experiment_path(exp_id), _model_bundle_path(exp_id)):
            if p.exists():
                p.unlink()
                existed = True
        return existed


def save_model_bundle(exp_id: str, bundle: dict[str, Any]) -> None:
    with _LOCK:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, _model_bundle_path(exp_id), compress=3)


def load_model_bundle(exp_id: str) -> dict[str, Any] | None:
    p = _model_bundle_path(exp_id)
    if not p.exists():
        return None
    return joblib.load(p)


def reset_workspace() -> None:
    with _LOCK:
        for folder in (DATASETS_DIR, EXPERIMENTS_DIR, MODELS_DIR):
            if folder.exists():
                shutil.rmtree(folder)
            folder.mkdir(parents=True, exist_ok=True)
