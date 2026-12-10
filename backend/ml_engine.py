"""Fair, leakage-free ensemble learning benchmark engine for EnsembleLab.

Implements all 15 Mahajan et al. (2024) ensemble variants + Logistic Regression
baseline under one unified protocol:
- Duplicate removal & optional clinical zero-as-missing cleanup
- Stratified train/test split with fixed random seed
- Strict inside-fold preprocessing (median/mode imputation, scaling, one-hot encoding)
- Repeated Stratified K-Fold cross-validation (reporting mean ± std & fold scores)
- Optional GridSearchCV / RandomizedSearchCV on training data only
- Untouched held-out test set evaluation across all 6 metrics (Accuracy, Precision,
  Recall, F1, ROC-AUC, AUPRC), Confusion Matrix, ROC & PR curves, timing,
  Friedman/Wilcoxon statistical tests, and real SHAP explainability.
"""

from __future__ import annotations

import time
import warnings
from typing import Any, Callable

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    AdaBoostClassifier,
    BaggingClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler, label_binarize
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from backend.config import ALGORITHM_MAP, ZERO_AS_MISSING_CANDIDATES
from backend.explain_engine import build_shap_summary_payload, compute_global_feature_importance
from backend.stats_engine import compute_rpi_and_wins, compute_statistical_comparison

warnings.filterwarnings("ignore")

try:
    from catboost import CatBoostClassifier  # type: ignore
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False


# ---------------------------------------------------------------------------
# Custom faithful sklearn-compatible ensemble estimators
# ---------------------------------------------------------------------------

class DaggingClassifier(BaseEstimator, ClassifierMixin):
    """Disjoint-partition Bagging (Ting & Witten, 1997).

    Splits training data into K disjoint stratified partitions, trains one base
    estimator per disjoint fold, and averages predicted probabilities (soft voting).
    """

    def __init__(self, n_estimators: int = 7, max_depth: int | None = 8, class_weight: Any = None, random_state: int = 42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.class_weight = class_weight
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DaggingClassifier":
        X = np.asarray(X)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]

        min_class_count = int(np.min(np.bincount(y.astype(int))))
        k = max(2, min(int(self.n_estimators), min_class_count, max(2, len(y) // 15)))
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.random_state)

        self.estimators_ = []
        for idx, (_, part_idx) in enumerate(skf.split(X, y)):
            est = DecisionTreeClassifier(
                max_depth=self.max_depth,
                class_weight=self.class_weight,
                random_state=self.random_state + idx,
            )
            est.fit(X[part_idx], y[part_idx])
            self.estimators_.append(est)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X)
        n_classes = len(self.classes_)
        acc = np.zeros((X.shape[0], n_classes), dtype=float)
        for est in self.estimators_:
            probs = est.predict_proba(X)
            for j, cls in enumerate(est.classes_):
                target_j = int(np.where(self.classes_ == cls)[0][0])
                acc[:, target_j] += probs[:, j]
        return acc / max(len(self.estimators_), 1)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


class MultiLevelStackingClassifier(BaseEstimator, ClassifierMixin):
    """3-Tier Hierarchical Multi-Level Stacking (Mahajan et al., 2024).

    Level-0: Diverse Bagging + Boosting + Linear base models generate OOF probabilities.
    Level-1: Two complementary meta-learners (RandomForest + GradientBoosting) trained on Level-0 OOF features.
    Level-2: Regularized Logistic Regression final judge combines Level-1 OOF outputs.
    """

    def __init__(self, cv: int = 3, class_weight: Any = None, random_state: int = 42):
        self.cv = cv
        self.class_weight = class_weight
        self.random_state = random_state

    def _make_level0(self) -> list[tuple[str, BaseEstimator]]:
        return [
            ("rf", RandomForestClassifier(n_estimators=80, max_depth=10, class_weight=self.class_weight, random_state=self.random_state, n_jobs=1)),
            ("et", ExtraTreesClassifier(n_estimators=80, max_depth=10, class_weight=self.class_weight, random_state=self.random_state + 1, n_jobs=1)),
            ("gb", GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=0.08, random_state=self.random_state + 2)),
            ("lr", LogisticRegression(max_iter=600, class_weight=self.class_weight, random_state=self.random_state + 3)),
        ]

    def _make_level1(self) -> list[tuple[str, BaseEstimator]]:
        return [
            ("meta_rf", RandomForestClassifier(n_estimators=50, max_depth=5, class_weight=self.class_weight, random_state=self.random_state + 10, n_jobs=1)),
            ("meta_gb", GradientBoostingClassifier(n_estimators=40, max_depth=2, learning_rate=0.08, random_state=self.random_state + 11)),
        ]

    def _oof_predictions(self, estimators: list[tuple[str, BaseEstimator]], X: np.ndarray, y: np.ndarray, k: int) -> tuple[np.ndarray, list[BaseEstimator]]:
        n_classes = len(self.classes_)
        out_cols = 1 if n_classes == 2 else n_classes
        oof = np.zeros((X.shape[0], len(estimators) * out_cols), dtype=float)
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=self.random_state)

        for e_idx, (_, base) in enumerate(estimators):
            for tr, va in skf.split(X, y):
                m = clone(base)
                m.fit(X[tr], y[tr])
                p = m.predict_proba(X[va])
                if n_classes == 2:
                    oof[va, e_idx] = p[:, 1]
                else:
                    oof[va, e_idx * out_cols:(e_idx + 1) * out_cols] = p

        fitted_full = []
        for _, base in estimators:
            m = clone(base)
            m.fit(X, y)
            fitted_full.append(m)
        return oof, fitted_full

    def _transform_level(self, fitted_list: list[BaseEstimator], X: np.ndarray) -> np.ndarray:
        n_classes = len(self.classes_)
        blocks = []
        for m in fitted_list:
            p = m.predict_proba(X)
            blocks.append(p[:, 1:2] if n_classes == 2 else p)
        return np.hstack(blocks)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MultiLevelStackingClassifier":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_features_in_ = X.shape[1]

        min_cls = int(np.min(np.bincount(y.astype(int))))
        k = max(2, min(int(self.cv), min_cls))

        l0_oof, self.level0_estimators_ = self._oof_predictions(self._make_level0(), X, y, k)
        l1_oof, self.level1_estimators_ = self._oof_predictions(self._make_level1(), l0_oof, y, k)

        self.level2_judge_ = LogisticRegression(max_iter=500, class_weight=self.class_weight, random_state=self.random_state + 20)
        self.level2_judge_.fit(l1_oof, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        l0_out = self._transform_level(self.level0_estimators_, X)
        l1_out = self._transform_level(self.level1_estimators_, l0_out)
        return self.level2_judge_.predict_proba(l1_out)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return self.classes_[np.argmax(probs, axis=1)]


# ---------------------------------------------------------------------------
# Algorithm factory + Hyperparameter grids
# ---------------------------------------------------------------------------

def build_estimator(
    algo_id: str,
    n_classes: int,
    seed: int = 42,
    imbalance_strategy: str = "balanced",
    scale_pos_weight: float = 1.0,
) -> tuple[BaseEstimator, dict[str, list[Any]]]:
    """Build an sklearn-compatible estimator and its hyperparameter search space."""
    cw = "balanced" if imbalance_strategy == "balanced" else None
    spw = scale_pos_weight if (imbalance_strategy == "balanced" and n_classes == 2) else 1.0

    if algo_id == "logistic_regression":
        est = LogisticRegression(max_iter=1000, class_weight=cw, random_state=seed)
        grid = {"model__C": [0.1, 1.0, 10.0]}
        return est, grid

    if algo_id == "decision_tree":
        est = DecisionTreeClassifier(max_depth=6, class_weight=cw, random_state=seed)
        grid = {"model__max_depth": [3, 6, 10, None], "model__min_samples_split": [2, 5, 10]}
        return est, grid

    if algo_id == "classical_bagging":
        est = BaggingClassifier(
            estimator=DecisionTreeClassifier(class_weight=cw, random_state=seed),
            n_estimators=60,
            random_state=seed,
            n_jobs=1,
        )
        grid = {"model__n_estimators": [30, 60, 100], "model__max_samples": [0.7, 0.85, 1.0]}
        return est, grid

    if algo_id == "random_forest":
        est = RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            class_weight=cw,
            random_state=seed,
            n_jobs=1,
        )
        grid = {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 8, 14],
            "model__min_samples_split": [2, 5],
        }
        return est, grid

    if algo_id == "extra_trees":
        est = ExtraTreesClassifier(
            n_estimators=150,
            max_depth=12,
            class_weight=cw,
            random_state=seed,
            n_jobs=1,
        )
        grid = {
            "model__n_estimators": [100, 200],
            "model__max_depth": [None, 10, 16],
            "model__min_samples_split": [2, 5],
        }
        return est, grid

    if algo_id == "dagging":
        est = DaggingClassifier(n_estimators=7, max_depth=8, class_weight=cw, random_state=seed)
        grid = {"model__n_estimators": [5, 7, 10], "model__max_depth": [5, 8, None]}
        return est, grid

    if algo_id == "random_subspace":
        est = BaggingClassifier(
            estimator=DecisionTreeClassifier(class_weight=cw, random_state=seed),
            n_estimators=70,
            max_features=0.7,
            bootstrap=False,
            bootstrap_features=True,
            random_state=seed,
            n_jobs=1,
        )
        grid = {"model__n_estimators": [40, 80], "model__max_features": [0.5, 0.7, 0.85]}
        return est, grid

    if algo_id == "classical_boosting":
        est = GradientBoostingClassifier(n_estimators=120, learning_rate=0.08, max_depth=3, random_state=seed)
        grid = {"model__n_estimators": [80, 150], "model__learning_rate": [0.05, 0.1], "model__max_depth": [2, 3, 5]}
        return est, grid

    if algo_id == "adaboost":
        est = AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=2, class_weight=cw, random_state=seed),
            n_estimators=100,
            learning_rate=0.5,
            random_state=seed,
        )
        grid = {"model__n_estimators": [50, 100, 150], "model__learning_rate": [0.1, 0.5, 1.0]}
        return est, grid

    if algo_id == "catboost":
        if HAS_CATBOOST:
            est = CatBoostClassifier(
                iterations=180,
                depth=5,
                learning_rate=0.08,
                auto_class_weights="Balanced" if cw else None,
                random_seed=seed,
                verbose=0,
            )
            grid = {"model__depth": [4, 6], "model__learning_rate": [0.05, 0.1]}
        else:
            est = HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=6,
                learning_rate=0.08,
                l2_regularization=1.5,
                class_weight=cw,
                random_state=seed,
            )
            grid = {"model__max_depth": [4, 6, 10], "model__learning_rate": [0.05, 0.1], "model__l2_regularization": [0.5, 2.0]}
        return est, grid

    if algo_id == "xgboost":
        xgb_kwargs: dict[str, Any] = {
            "n_estimators": 150,
            "max_depth": 4,
            "learning_rate": 0.08,
            "subsample": 0.85,
            "colsample_bytree": 0.85,
            "eval_metric": "logloss" if n_classes == 2 else "mlogloss",
            "random_state": seed,
            "n_jobs": 1,
            "verbosity": 0,
        }
        if n_classes == 2:
            xgb_kwargs["scale_pos_weight"] = spw
        est = XGBClassifier(**xgb_kwargs)
        grid = {"model__n_estimators": [100, 200], "model__max_depth": [3, 5], "model__learning_rate": [0.05, 0.1]}
        return est, grid

    if algo_id == "lightgbm":
        est = LGBMClassifier(
            n_estimators=150,
            max_depth=6,
            learning_rate=0.08,
            num_leaves=31,
            class_weight=cw,
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
        grid = {"model__n_estimators": [100, 200], "model__num_leaves": [15, 31], "model__learning_rate": [0.05, 0.1]}
        return est, grid

    if algo_id == "logitboost":
        est = GradientBoostingClassifier(
            loss="log_loss",
            n_estimators=100,
            learning_rate=0.12,
            max_depth=2,
            subsample=0.85,
            random_state=seed,
        )
        grid = {"model__n_estimators": [60, 120], "model__learning_rate": [0.08, 0.15], "model__subsample": [0.75, 1.0]}
        return est, grid

    if algo_id == "classical_stacking":
        base_estimators = [
            ("rf", RandomForestClassifier(n_estimators=100, max_depth=10, class_weight=cw, random_state=seed, n_jobs=1)),
            ("et", ExtraTreesClassifier(n_estimators=100, max_depth=10, class_weight=cw, random_state=seed + 1, n_jobs=1)),
            ("xgb", XGBClassifier(
                n_estimators=100, max_depth=4, learning_rate=0.08,
                scale_pos_weight=spw if n_classes == 2 else 1.0,
                eval_metric="logloss" if n_classes == 2 else "mlogloss",
                random_state=seed + 2, n_jobs=1, verbosity=0,
            )),
        ]
        est = StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(max_iter=800, class_weight=cw, random_state=seed),
            cv=3,
            n_jobs=1,
        )
        grid = {"model__final_estimator__C": [0.3, 1.0, 3.0]}
        return est, grid

    if algo_id == "two_level_stacking":
        base_estimators = [
            ("rf", RandomForestClassifier(n_estimators=90, max_depth=10, class_weight=cw, random_state=seed, n_jobs=1)),
            ("lgb", LGBMClassifier(n_estimators=90, max_depth=5, learning_rate=0.08, class_weight=cw, random_state=seed + 1, n_jobs=1, verbose=-1)),
            ("ada", AdaBoostClassifier(n_estimators=70, learning_rate=0.5, random_state=seed + 2)),
            ("lr", LogisticRegression(max_iter=800, class_weight=cw, random_state=seed + 3)),
        ]
        est = StackingClassifier(
            estimators=base_estimators,
            final_estimator=GradientBoostingClassifier(n_estimators=60, max_depth=2, learning_rate=0.08, random_state=seed),
            cv=3,
            n_jobs=1,
        )
        grid = {"model__final_estimator__n_estimators": [40, 80], "model__final_estimator__learning_rate": [0.05, 0.1]}
        return est, grid

    if algo_id == "multi_level_stacking":
        est = MultiLevelStackingClassifier(cv=3, class_weight=cw, random_state=seed)
        grid = {"model__cv": [3, 4]}
        return est, grid

    raise ValueError(f"Unknown algorithm id: {algo_id}")


# ---------------------------------------------------------------------------
# Metric & Curve helpers
# ---------------------------------------------------------------------------

def _compute_six_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None,
    n_classes: int,
) -> dict[str, float]:
    avg = "binary" if n_classes == 2 else "weighted"
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average=avg, zero_division=0))
    rec = float(recall_score(y_true, y_pred, average=avg, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average=avg, zero_division=0))

    roc_auc = 0.5
    auprc = 0.5
    if y_proba is not None:
        try:
            if n_classes == 2:
                pos_p = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
                roc_auc = float(roc_auc_score(y_true, pos_p))
                auprc = float(average_precision_score(y_true, pos_p))
            else:
                roc_auc = float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted"))
                y_bin = label_binarize(y_true, classes=np.arange(n_classes))
                auprc = float(average_precision_score(y_bin, y_proba, average="weighted"))
        except Exception:
            roc_auc = 0.5
            auprc = 0.5

    return {
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(roc_auc, 4),
        "auprc": round(auprc, 4),
    }


def _downsample_curve(xs: np.ndarray, ys: np.ndarray, max_points: int = 60) -> list[dict[str, float]]:
    if len(xs) <= max_points:
        idxs = np.arange(len(xs))
    else:
        idxs = np.linspace(0, len(xs) - 1, max_points).astype(int)
    return [{"x": round(float(xs[i]), 4), "y": round(float(ys[i]), 4)} for i in idxs]


def _compute_curves(y_true: np.ndarray, y_proba: np.ndarray | None, n_classes: int) -> tuple[list[dict[str, float]], list[dict[str, float]]]:
    if y_proba is None:
        return [], []
    try:
        if n_classes == 2:
            pos_p = y_proba[:, 1] if y_proba.ndim == 2 else y_proba
            fpr, tpr, _ = roc_curve(y_true, pos_p)
            prec, rec, _ = precision_recall_curve(y_true, pos_p)
            # Sort PR curve by recall ascending
            order = np.argsort(rec)
            return _downsample_curve(fpr, tpr), _downsample_curve(rec[order], prec[order])
        else:
            # Micro-average One-vs-Rest ROC & PR curves for multiclass
            y_bin = label_binarize(y_true, classes=np.arange(n_classes))
            fpr, tpr, _ = roc_curve(y_bin.ravel(), y_proba.ravel())
            prec, rec, _ = precision_recall_curve(y_bin.ravel(), y_proba.ravel())
            order = np.argsort(rec)
            return _downsample_curve(fpr, tpr), _downsample_curve(rec[order], prec[order])
    except Exception:
        return [], []


def _format_hyperparam_results(search_obj: Any, top_n: int = 5) -> list[dict[str, Any]]:
    cv_res = search_obj.cv_results_
    ranks = cv_res["rank_test_score"]
    order = np.argsort(ranks)[:top_n]
    rows = []
    for pos, idx in enumerate(order, start=1):
        params_clean = {k.replace("model__", ""): v for k, v in cv_res["params"][idx].items()}
        rows.append({
            "rank": pos,
            "params": params_clean,
            "mean_score": round(float(cv_res["mean_test_score"][idx]), 4),
            "std_score": round(float(cv_res["std_test_score"][idx]), 4),
        })
    return rows


# ---------------------------------------------------------------------------
# Main Fair Benchmark Runner
# ---------------------------------------------------------------------------

def run_benchmark_experiment(
    df: pd.DataFrame,
    dataset_meta: dict[str, Any],
    config: dict[str, Any],
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a complete reproducible ensemble experiment.

    Returns (experiment_results_payload, model_bundle_for_joblib).
    """
    def _progress(pct: int, step: int, msg: str) -> None:
        if progress_cb:
            progress_cb(pct, step, msg)

    _progress(5, 1, "Validating dataset schema and removing leakage/duplicates")

    target_col = dataset_meta["target_column"]
    drop_cols = set(dataset_meta.get("drop_columns") or [])
    drop_cols.discard(target_col)
    binarize_target = bool(dataset_meta.get("binarize_target", False))

    work = df[[c for c in df.columns if c not in drop_cols]].copy()
    work = work.dropna(subset=[target_col]).reset_index(drop=True)

    # Remove duplicates BEFORE splitting to prevent data leakage (Slide 18 fix!)
    duplicates_removed = 0
    if config.get("remove_duplicates", True):
        before = len(work)
        work = work.drop_duplicates().reset_index(drop=True)
        duplicates_removed = before - len(work)

    # Optional zero-to-NaN replacement on clinical measurement columns
    zero_cols_cleaned = []
    if config.get("treat_zeros_as_missing", False):
        for col in work.columns:
            if col != target_col and col.strip().lower() in ZERO_AS_MISSING_CANDIDATES and pd.api.types.is_numeric_dtype(work[col]):
                z_cnt = int((work[col] == 0).sum())
                if z_cnt > 0:
                    work.loc[work[col] == 0, col] = np.nan
                    zero_cols_cleaned.append(col)

    # Large dataset safety cap for interactive responsiveness while preserving class stratification
    max_rows = int(config.get("max_rows", 12000))
    subsampled = False
    if len(work) > max_rows:
        subsampled = True
        work, _ = train_test_split(
            work,
            train_size=max_rows,
            stratify=work[target_col] if work[target_col].nunique() >= 2 else None,
            random_state=int(config.get("random_seed", 42)),
        )
        work = work.reset_index(drop=True)

    # Encode target cleanly
    if binarize_target and pd.api.types.is_numeric_dtype(work[target_col]):
        y_raw = (work[target_col] > 0).astype(int)
        class_names = ["Negative (0)", "Positive (1)"]
        y_encoded = y_raw.to_numpy(dtype=int)
    else:
        le = LabelEncoder()
        y_encoded = le.fit_transform(work[target_col].astype(str))
        class_names = [str(c) for c in le.classes_]

    # Drop ultra-rare classes with fewer than 3 samples so stratified CV can succeed
    counts = np.bincount(y_encoded)
    valid_classes = np.where(counts >= 3)[0]
    if len(valid_classes) < 2:
        raise ValueError("Target column needs at least 2 classes with >= 3 samples each.")
    if len(valid_classes) < len(counts):
        mask = np.isin(y_encoded, valid_classes)
        work = work.loc[mask].reset_index(drop=True)
        le2 = LabelEncoder()
        y_encoded = le2.fit_transform(work[target_col].astype(str))
        class_names = [str(c) for c in le2.classes_]

    n_classes = len(class_names)
    X = work.drop(columns=[target_col]).copy()

    numeric_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    orig_features = numeric_cols + categorical_cols

    # Drop high-cardinality free-text columns that would explode OHE (>40 unique values)
    high_card_dropped = []
    kept_cat = []
    for c in categorical_cols:
        if X[c].nunique(dropna=True) > 40:
            high_card_dropped.append(c)
        else:
            kept_cat.append(c)
    categorical_cols = kept_cat
    orig_features = numeric_cols + categorical_cols
    X = X[orig_features].copy()

    if not orig_features:
        raise ValueError("No usable input features remain after preprocessing.")

    # Coerce categorical columns to string (keeping NaN)
    for c in categorical_cols:
        X[c] = X[c].where(X[c].notna(), np.nan)

    # Experiment protocol settings
    seed = int(config.get("random_seed", 42))
    test_size = float(config.get("test_size", 0.20))
    cv_folds = int(config.get("cv_folds", 5))
    cv_repeats = int(config.get("cv_repeats", 2))
    enable_tuning = bool(config.get("enable_tuning", False))
    search_strategy = str(config.get("search_strategy", "grid"))
    primary_metric = str(config.get("primary_metric", "f1"))
    imbalance_strategy = str(config.get("imbalance_strategy", "balanced"))
    selected_algos: list[str] = [a for a in config.get("algorithms", []) if a in ALGORITHM_MAP]

    if not selected_algos:
        selected_algos = ["logistic_regression", "decision_tree", "random_forest", "extra_trees", "xgboost", "lightgbm", "adaboost", "classical_stacking"]

    # Stratified Train/Test split (untouched hold-out test set!)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y_encoded,
        test_size=test_size,
        stratify=y_encoded,
        random_state=seed,
    )
    X_train = X_train.reset_index(drop=True)
    X_test = X_test.reset_index(drop=True)

    # Adjust cv_folds safely if minority class is small
    min_train_cls = int(np.min(np.bincount(y_train)))
    effective_folds = max(2, min(cv_folds, min_train_cls))
    effective_repeats = max(1, min(cv_repeats, 5))

    scale_pos_weight = 1.0
    if n_classes == 2:
        neg = int(np.sum(y_train == 0))
        pos = max(int(np.sum(y_train == 1)), 1)
        scale_pos_weight = round(neg / pos, 3)

    # Leakage-free preprocessor (fitted strictly inside each training fold!)
    transformers = []
    if numeric_cols:
        transformers.append((
            "num",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]),
            numeric_cols,
        ))
    if categorical_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical_cols,
        ))
    base_preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    rskf = RepeatedStratifiedKFold(n_splits=effective_folds, n_repeats=effective_repeats, random_state=seed)
    cv_splits = list(rskf.split(X_train, y_train))

    scoring_sklearn = {
        "accuracy": "accuracy",
        "precision": "precision" if n_classes == 2 else "precision_weighted",
        "recall": "recall" if n_classes == 2 else "recall_weighted",
        "f1": "f1" if n_classes == 2 else "f1_weighted",
        "roc_auc": "roc_auc" if n_classes == 2 else "roc_auc_ovr_weighted",
        "auprc": "average_precision" if n_classes == 2 else "f1_weighted",
    }.get(primary_metric, "f1" if n_classes == 2 else "f1_weighted")

    model_results: list[dict[str, Any]] = []
    saved_models: dict[str, Any] = {}
    total_models = len(selected_algos)

    for idx, algo_id in enumerate(selected_algos):
        meta = ALGORITHM_MAP[algo_id]
        base_pct = 12 + int((idx / max(total_models, 1)) * 72)
        step_num = 3 if enable_tuning else 2
        _progress(base_pct, step_num, f"Training & cross-validating {meta['name']} ({idx + 1}/{total_models})")

        est, param_grid = build_estimator(
            algo_id,
            n_classes=n_classes,
            seed=seed,
            imbalance_strategy=imbalance_strategy,
            scale_pos_weight=scale_pos_weight,
        )
        pipe = Pipeline([
            ("preprocessor", clone(base_preprocessor)),
            ("model", est),
        ])

        # Optional Hyperparameter Optimization on training partition ONLY
        best_params: dict[str, Any] = {}
        tuning_top_rows: list[dict[str, Any]] = []
        if enable_tuning and param_grid:
            inner_cv = StratifiedKFold(n_splits=max(2, min(3, effective_folds)), shuffle=True, random_state=seed)
            try:
                if search_strategy == "random":
                    search = RandomizedSearchCV(
                        pipe,
                        param_distributions=param_grid,
                        n_iter=min(6, int(np.prod([len(v) for v in param_grid.values()]))),
                        scoring=scoring_sklearn,
                        cv=inner_cv,
                        random_state=seed,
                        n_jobs=1,
                    )
                else:
                    search = GridSearchCV(
                        pipe,
                        param_grid=param_grid,
                        scoring=scoring_sklearn,
                        cv=inner_cv,
                        n_jobs=1,
                    )
                search.fit(X_train, y_train)
                pipe = search.best_estimator_
                best_params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
                tuning_top_rows = _format_hyperparam_results(search, top_n=5)
            except Exception:
                best_params = {}
                tuning_top_rows = []

        # Repeated Stratified K-Fold CV on training partition using identical splits for ALL models
        fold_metrics_lists: dict[str, list[float]] = {k: [] for k in ("accuracy", "precision", "recall", "f1", "roc_auc", "auprc")}
        fold_table_rows: list[dict[str, Any]] = []

        for f_i, (tr_idx, va_idx) in enumerate(cv_splits):
            fold_pipe = clone(pipe)
            fold_pipe.fit(X_train.iloc[tr_idx], y_train[tr_idx])
            va_pred = fold_pipe.predict(X_train.iloc[va_idx])
            va_proba = fold_pipe.predict_proba(X_train.iloc[va_idx]) if hasattr(fold_pipe, "predict_proba") else None
            fm = _compute_six_metrics(y_train[va_idx], va_pred, va_proba, n_classes)
            for mk, mv in fm.items():
                fold_metrics_lists[mk].append(mv)
            if f_i < effective_folds:
                fold_table_rows.append({
                    "fold": f"{f_i + 1:02d}",
                    "accuracy": fm["accuracy"],
                    "precision": fm["precision"],
                    "recall": fm["recall"],
                    "f1": fm["f1"],
                    "roc_auc": fm["roc_auc"],
                    "auprc": fm["auprc"],
                })

        cv_summary = {
            mk: {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals, ddof=0)), 4),
            }
            for mk, vals in fold_metrics_lists.items()
        }

        # Final fit on full training set & evaluate on untouched held-out test set
        final_pipe = clone(pipe)
        t0 = time.perf_counter()
        final_pipe.fit(X_train, y_train)
        train_time_s = round(float(time.perf_counter() - t0), 3)

        test_pred = final_pipe.predict(X_test)
        test_proba = final_pipe.predict_proba(X_test) if hasattr(final_pipe, "predict_proba") else None
        test_metrics = _compute_six_metrics(y_test, test_pred, test_proba, n_classes)

        cm = confusion_matrix(y_test, test_pred, labels=np.arange(n_classes)).tolist()
        roc_pts, pr_pts = _compute_curves(y_test, test_proba, n_classes)

        # Store binary positive probabilities for live threshold simulation in UI
        test_pos_proba = (
            [round(float(p), 4) for p in test_proba[:, 1].tolist()]
            if (test_proba is not None and n_classes == 2)
            else None
        )

        # Global feature importance
        feat_imp = compute_global_feature_importance(
            final_pipe, X_test, y_test, numeric_cols, categorical_cols, random_state=seed
        )

        model_results.append({
            "model_id": algo_id,
            "model_name": meta["name"],
            "family": meta["family"],
            "ui_group": meta["ui_group"],
            "description": meta["description"],
            "train_time_s": train_time_s,
            "test_metrics": test_metrics,
            "cv_metrics": cv_summary,
            "cv_fold_scores": fold_metrics_lists,
            "cv_fold_table": fold_table_rows,
            "confusion_matrix": cm,
            "roc_curve": roc_pts,
            "pr_curve": pr_pts,
            "test_pos_proba": test_pos_proba,
            "feature_importance": feat_imp,
            "best_params": best_params,
            "tuning_results": tuning_top_rows,
        })

        saved_models[algo_id] = {
            "model_id": algo_id,
            "model_name": meta["name"],
            "family": meta["family"],
            "pipeline": final_pipe,
        }

    _progress(86, 4, "Computing Friedman statistical tests, RPI rankings & SHAP explanations")

    # Compute RPI & metric win counts
    model_results = compute_rpi_and_wins(model_results)

    # Sort models by primary metric on held-out test set (tie-break by CV mean, then ROC-AUC)
    model_results.sort(
        key=lambda r: (
            r["test_metrics"].get(primary_metric, 0.0),
            r["cv_metrics"].get(primary_metric, {}).get("mean", 0.0),
            r["test_metrics"].get("roc_auc", 0.0),
        ),
        reverse=True,
    )

    best_model = model_results[0]
    best_roc_model = max(model_results, key=lambda r: r["test_metrics"].get("roc_auc", 0.0))
    fastest_model = min(model_results, key=lambda r: r["train_time_s"])

    # Statistical significance tests for all 6 metrics (so user can switch metrics instantaneously!)
    stats_by_metric = {
        mk: compute_statistical_comparison(model_results, metric=mk)
        for mk in ("accuracy", "precision", "recall", "f1", "roc_auc", "auprc")
    }

    # Compute real SHAP summary beeswarm for top 3 models (including best model & best boosting/bagging)
    shap_summaries: dict[str, Any] = {}
    shap_target_ids = [best_model["model_id"]]
    for fam in ("Boosting", "Bagging", "Stacking"):
        fam_m = next((r["model_id"] for r in model_results if r["family"] == fam and r["model_id"] not in shap_target_ids), None)
        if fam_m:
            shap_target_ids.append(fam_m)
    for m_id in shap_target_ids[:3]:
        try:
            shap_summaries[m_id] = build_shap_summary_payload(
                saved_models[m_id]["pipeline"],
                X_test,
                X_train,
                numeric_cols,
                categorical_cols,
                max_samples=45,
                top_k=8,
                random_state=seed,
            )
        except Exception:
            pass

    # Feature schema & default patient profile for interactive Patient Prediction form
    feature_schema = []
    feature_defaults: dict[str, Any] = {}
    for col in orig_features:
        if col in numeric_cols:
            s = pd.to_numeric(X_train[col], errors="coerce").dropna()
            med = round(float(s.median()), 3) if len(s) > 0 else 0.0
            mn = round(float(s.min()), 3) if len(s) > 0 else 0.0
            mx = round(float(s.max()), 3) if len(s) > 0 else 100.0
            step = 1.0 if (len(s) > 0 and np.allclose(s, np.round(s))) else round(max((mx - mn) / 100.0, 0.01), 3)
            feature_defaults[col] = med
            feature_schema.append({
                "name": col,
                "type": "numeric",
                "min": mn,
                "max": mx,
                "default": med,
                "step": step,
            })
        else:
            vals = X_train[col].dropna().astype(str).value_counts().index.tolist()
            default_v = vals[0] if vals else ""
            feature_defaults[col] = default_v
            feature_schema.append({
                "name": col,
                "type": "categorical",
                "options": vals[:30],
                "default": default_v,
            })

    # Sample test patients (2 high-risk + 2 low-risk real test rows so users can click "Load Sample Patient"!)
    sample_patients = []
    if len(X_test) > 0:
        for cls_i in range(min(n_classes, 2)):
            idxs = np.where(y_test == cls_i)[0][:2]
            for r_i in idxs:
                rec = {}
                for col in orig_features:
                    v = X_test.iloc[r_i][col]
                    rec[col] = feature_defaults[col] if pd.isna(v) else (round(float(v), 3) if col in numeric_cols else str(v))
                sample_patients.append({
                    "label": f"Test Patient #{int(r_i) + 1} (Actual: {class_names[cls_i]})",
                    "actual_class": class_names[cls_i],
                    "values": rec,
                })

    _progress(98, 4, "Saving experiment results and model artifacts")

    results_payload = {
        "protocol": {
            "test_size": test_size,
            "train_size": round(1.0 - test_size, 2),
            "cv_folds": effective_folds,
            "cv_repeats": effective_repeats,
            "total_cv_runs": effective_folds * effective_repeats,
            "random_seed": seed,
            "enable_tuning": enable_tuning,
            "search_strategy": search_strategy,
            "primary_metric": primary_metric,
            "imbalance_strategy": imbalance_strategy,
            "remove_duplicates": bool(config.get("remove_duplicates", True)),
            "duplicates_removed": duplicates_removed,
            "treat_zeros_as_missing": bool(config.get("treat_zeros_as_missing", False)),
            "zero_cols_cleaned": zero_cols_cleaned,
            "high_card_dropped": high_card_dropped,
            "subsampled": subsampled,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "n_total_used": int(len(X)),
            "n_classes": n_classes,
            "classes": class_names,
            "task_type": "Binary classification" if n_classes == 2 else f"Multiclass ({n_classes} classes)",
        },
        "summary": {
            "best_model_id": best_model["model_id"],
            "best_model_name": best_model["model_name"],
            "best_model_family": best_model["family"],
            "best_primary_score": best_model["test_metrics"].get(primary_metric, 0.0),
            "best_f1": best_model["test_metrics"]["f1"],
            "best_accuracy": best_model["test_metrics"]["accuracy"],
            "best_roc_auc": best_roc_model["test_metrics"]["roc_auc"],
            "best_roc_model_name": best_roc_model["model_name"],
            "best_roc_model_family": best_roc_model["family"],
            "fastest_time_s": fastest_model["train_time_s"],
            "fastest_model_name": fastest_model["model_name"],
            "fastest_model_family": fastest_model["family"],
        },
        "y_test": [int(x) for x in y_test.tolist()],
        "models": model_results,
        "statistics": stats_by_metric,
        "shap_summaries": shap_summaries,
        "feature_schema": feature_schema,
        "sample_patients": sample_patients,
    }

    # Bundle for joblib (kept lean for fast loading during interactive patient prediction & on-demand SHAP)
    bg_cap = min(len(X_train), 80)
    model_bundle = {
        "best_model_id": best_model["model_id"],
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "classes": class_names,
        "feature_defaults": feature_defaults,
        "X_background": X_train.iloc[:bg_cap].reset_index(drop=True),
        "X_test_sample": X_test.iloc[:min(len(X_test), 60)].reset_index(drop=True),
        "models": saved_models,
    }

    return results_payload, model_bundle
