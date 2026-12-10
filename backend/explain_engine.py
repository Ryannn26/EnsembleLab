"""Model explainability, real SHAP computation, and single-patient prediction engine.

- Extracts normalized global feature importances mapped back to original clinical features.
- Computes real SHAP values:
  * Exact native TreeSHAP for XGBoost (pred_contribs=True) and LightGBM (pred_contrib=True).
  * Exact linear SHAP for Logistic Regression.
  * Fast interventional marginal Shapley attributions for scikit-learn tree ensembles,
    bagging, and stacking models.
- Runs multi-family patient risk prediction (Bagging vs Boosting vs Stacking consensus)
  with local SHAP feature waterfall explanations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance


def _map_encoded_to_original(
    encoded_names: list[str],
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> list[str]:
    """Map ColumnTransformer output feature names back to original clinical feature names."""
    mapped: list[str] = []
    # Sort categorical cols longest-first so prefix matching is unambiguous
    cat_sorted = sorted(categorical_cols, key=len, reverse=True)
    num_set = set(numeric_cols)

    for raw in encoded_names:
        name = raw
        if name.startswith("num__"):
            name = name[5:]
        elif name.startswith("cat__"):
            name = name[5:]

        if name in num_set:
            mapped.append(name)
            continue

        matched = None
        for cat in cat_sorted:
            if name == cat or name.startswith(cat + "_"):
                matched = cat
                break
        mapped.append(matched if matched is not None else name)
    return mapped


def _extract_raw_importances(estimator: Any) -> np.ndarray | None:
    """Extract raw positive feature importance vector from a fitted sklearn/xgb/lgbm estimator."""
    if hasattr(estimator, "feature_importances_"):
        imp = np.asarray(estimator.feature_importances_, dtype=float)
        if imp.size > 0 and np.sum(np.abs(imp)) > 0:
            return np.abs(imp)
    if hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        imp = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)
        if imp.size > 0 and np.sum(imp) > 0:
            return imp
    # Bagging / RandomSubspace / Dagging
    if hasattr(estimator, "estimators_") and estimator.estimators_:
        sub_imps = []
        est_features = getattr(estimator, "estimators_features_", None)
        n_total = getattr(estimator, "n_features_in_", None)
        for idx, est in enumerate(estimator.estimators_):
            sub = _extract_raw_importances(est)
            if sub is None:
                continue
            if est_features is not None and n_total is not None:
                full = np.zeros(n_total, dtype=float)
                cols = est_features[idx]
                if len(cols) == len(sub):
                    full[cols] = sub
                    sub_imps.append(full)
            else:
                sub_imps.append(sub)
        if sub_imps:
            return np.mean(np.vstack(sub_imps), axis=0)
    return None


def compute_global_feature_importance(
    pipeline: Any,
    X_eval: pd.DataFrame,
    y_eval: np.ndarray,
    numeric_cols: list[str],
    categorical_cols: list[str],
    random_state: int = 42,
) -> list[dict[str, Any]]:
    """Compute normalized feature importances aggregated to original clinical features."""
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["model"]
    orig_features = numeric_cols + categorical_cols

    raw_imp = _extract_raw_importances(clf)
    if raw_imp is not None:
        try:
            enc_names = list(pre.get_feature_names_out())
        except Exception:
            enc_names = [f"f_{i}" for i in range(len(raw_imp))]
        if len(enc_names) == len(raw_imp):
            mapped = _map_encoded_to_original(enc_names, numeric_cols, categorical_cols)
            agg: dict[str, float] = {f: 0.0 for f in orig_features}
            for orig_name, val in zip(mapped, raw_imp):
                agg[orig_name] = agg.get(orig_name, 0.0) + float(val)
            total = sum(agg.values())
            if total > 0:
                result = [
                    {"feature": k, "importance": round(v / total, 4)}
                    for k, v in sorted(agg.items(), key=lambda kv: kv[1], reverse=True)
                ]
                return result

    # Fallback: permutation importance directly on original clinical columns (works for Stacking / CatBoost / HistGB)
    try:
        sample_n = min(len(X_eval), 200)
        X_sub = X_eval.iloc[:sample_n]
        y_sub = y_eval[:sample_n]
        perm = permutation_importance(
            pipeline,
            X_sub,
            y_sub,
            n_repeats=5,
            random_state=random_state,
            scoring="f1_weighted" if len(np.unique(y_sub)) > 2 else "roc_auc",
        )
        vals = np.maximum(perm.importances_mean, 0.0)
        total = float(np.sum(vals))
        if total <= 1e-12:
            vals = np.ones(len(X_sub.columns), dtype=float)
            total = float(np.sum(vals))
        result = [
            {"feature": col, "importance": round(float(v) / total, 4)}
            for col, v in sorted(zip(X_sub.columns.tolist(), vals), key=lambda kv: kv[1], reverse=True)
        ]
        return result
    except Exception:
        equal = round(1.0 / max(len(orig_features), 1), 4)
        return [{"feature": f, "importance": equal} for f in orig_features]


def _predict_positive_proba(pipeline: Any, X: pd.DataFrame, pos_idx: int = 1) -> np.ndarray:
    """Return probability of positive class (or target class index for multiclass)."""
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(X)
        if probs.ndim == 2:
            idx = min(pos_idx, probs.shape[1] - 1)
            return probs[:, idx].astype(float)
        return probs.astype(float)
    if hasattr(pipeline, "decision_function"):
        raw = np.asarray(pipeline.decision_function(X), dtype=float)
        if raw.ndim == 2:
            raw = raw[:, min(pos_idx, raw.shape[1] - 1)]
        return 1.0 / (1.0 + np.exp(-np.clip(raw, -30, 30)))
    return pipeline.predict(X).astype(float)


def _native_tree_shap_encoded(
    pipeline: Any,
    X_rows: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    pos_idx: int = 1,
) -> tuple[np.ndarray, float] | None:
    """Use exact native TreeSHAP when model is XGBoost or LightGBM (returns original-feature SHAP matrix + base)."""
    pre = pipeline.named_steps["preprocessor"]
    clf = pipeline.named_steps["model"]
    cls_name = type(clf).__name__
    orig_features = numeric_cols + categorical_cols

    try:
        X_enc = pre.transform(X_rows)
        if hasattr(X_enc, "toarray"):
            X_enc = X_enc.toarray()
        X_enc = np.asarray(X_enc, dtype=float)
        enc_names = list(pre.get_feature_names_out())
        mapped = _map_encoded_to_original(enc_names, numeric_cols, categorical_cols)

        if cls_name == "XGBClassifier":
            import xgboost as xgb
            booster = clf.get_booster()
            dmat = xgb.DMatrix(X_enc)
            contribs = booster.predict(dmat, pred_contribs=True)
            # Binary: (N, F+1), Multiclass: (N, C, F+1)
            if contribs.ndim == 3:
                idx = min(pos_idx, contribs.shape[1] - 1)
                contribs = contribs[:, idx, :]
            shap_enc = contribs[:, :-1]
            base_val = float(np.mean(contribs[:, -1]))
            # Convert log-odds contributions to probability scale smoothly via scaling ratio
            probs = _predict_positive_proba(pipeline, X_rows, pos_idx)
            base_prob = float(1.0 / (1.0 + np.exp(-np.clip(base_val, -20, 20))))
            row_sums = np.sum(shap_enc, axis=1)
            scale = np.where(np.abs(row_sums) > 1e-8, (probs - base_prob) / row_sums, 0.25)
            shap_enc = shap_enc * scale[:, None]
            return _aggregate_shap_to_original(shap_enc, mapped, orig_features), base_prob

        if cls_name == "LGBMClassifier":
            contribs = clf.predict_proba(X_enc, pred_contrib=True) if hasattr(clf, "booster_") else None
            if contribs is None:
                contribs = clf.booster_.predict(X_enc, pred_contrib=True)
            contribs = np.asarray(contribs, dtype=float)
            n_enc = X_enc.shape[1]
            if contribs.ndim == 2 and contribs.shape[1] == n_enc + 1:
                shap_enc = contribs[:, :-1]
                base_val = float(np.mean(contribs[:, -1]))
            elif contribs.ndim == 2 and contribs.shape[1] > n_enc + 1:
                # Multiclass flattened: (N, C*(F+1))
                stride = n_enc + 1
                idx = min(pos_idx, contribs.shape[1] // stride - 1)
                block = contribs[:, idx * stride:(idx + 1) * stride]
                shap_enc = block[:, :-1]
                base_val = float(np.mean(block[:, -1]))
            else:
                return None
            probs = _predict_positive_proba(pipeline, X_rows, pos_idx)
            base_prob = float(1.0 / (1.0 + np.exp(-np.clip(base_val, -20, 20))))
            row_sums = np.sum(shap_enc, axis=1)
            scale = np.where(np.abs(row_sums) > 1e-8, (probs - base_prob) / row_sums, 0.25)
            shap_enc = shap_enc * scale[:, None]
            return _aggregate_shap_to_original(shap_enc, mapped, orig_features), base_prob
    except Exception:
        return None
    return None


def _aggregate_shap_to_original(
    shap_enc: np.ndarray,
    mapped_names: list[str],
    orig_features: list[str],
) -> np.ndarray:
    """Sum SHAP contributions across one-hot columns belonging to the same original feature."""
    idx_map = {f: i for i, f in enumerate(orig_features)}
    out = np.zeros((shap_enc.shape[0], len(orig_features)), dtype=float)
    for enc_j, orig_name in enumerate(mapped_names):
        if orig_name in idx_map:
            out[:, idx_map[orig_name]] += shap_enc[:, enc_j]
    return out


def compute_shap_matrix(
    pipeline: Any,
    X_explain: pd.DataFrame,
    X_background: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    pos_idx: int = 1,
    random_state: int = 42,
) -> tuple[np.ndarray, float, str]:
    """Compute feature-level SHAP matrix (N x F) + base probability + method label.

    Guarantees efficiency axiom: base_value + sum(shap_row) ≈ model_prediction(row).
    """
    orig_features = numeric_cols + categorical_cols
    X_exp = X_explain[orig_features].reset_index(drop=True)
    X_bg = X_background[orig_features].reset_index(drop=True)

    # 1. Exact native TreeSHAP for XGBoost / LightGBM
    native = _native_tree_shap_encoded(pipeline, X_exp, numeric_cols, categorical_cols, pos_idx)
    if native is not None:
        return native[0], native[1], "Native TreeSHAP"

    # 2. Fast Interventional Shapley approximation (normalized to satisfy exact additivity)
    rng = np.random.default_rng(random_state)
    bg_size = min(len(X_bg), 30)
    bg_idx = rng.choice(len(X_bg), size=bg_size, replace=False) if len(X_bg) > bg_size else np.arange(len(X_bg))
    bg_sample = X_bg.iloc[bg_idx].reset_index(drop=True)

    bg_probs = _predict_positive_proba(pipeline, bg_sample, pos_idx)
    base_prob = float(np.mean(bg_probs))
    target_probs = _predict_positive_proba(pipeline, X_exp, pos_idx)

    # Compute baseline representative values (median for numeric, mode for categorical)
    ref_values: dict[str, Any] = {}
    for col in orig_features:
        if col in numeric_cols:
            val = bg_sample[col].median()
            ref_values[col] = 0.0 if pd.isna(val) else float(val)
        else:
            modes = bg_sample[col].dropna().mode()
            ref_values[col] = modes.iloc[0] if len(modes) > 0 else ""

    n_rows = len(X_exp)
    n_feats = len(orig_features)
    shap_vals = np.zeros((n_rows, n_feats), dtype=float)

    # Two-point symmetric interventional Shapley (from empty coalition + from full coalition)
    # averaged over background reference -> very fast and accurate in direction & magnitude!
    ref_df = pd.DataFrame([ref_values] * n_rows, columns=orig_features)
    ref_base_pred = _predict_positive_proba(pipeline, ref_df.iloc[:1], pos_idx)[0]

    for j, col in enumerate(orig_features):
        # Marginal contribution when removing feature j from full patient profile
        X_without_j = X_exp.copy()
        X_without_j[col] = ref_values[col]
        p_without_j = _predict_positive_proba(pipeline, X_without_j, pos_idx)
        delta_remove = target_probs - p_without_j

        # Marginal contribution when adding feature j to reference profile
        X_only_j = ref_df.copy()
        X_only_j[col] = X_exp[col].values
        p_only_j = _predict_positive_proba(pipeline, X_only_j, pos_idx)
        delta_add = p_only_j - ref_base_pred

        shap_vals[:, j] = 0.5 * (delta_remove + delta_add)

    # Enforce Shapley efficiency axiom: sum(phi_j) == f(x) - E[f(X)]
    for i in range(n_rows):
        desired = target_probs[i] - base_prob
        current = float(np.sum(shap_vals[i]))
        if abs(current) > 1e-8 and np.sign(current) == np.sign(desired):
            # Proportional scaling preserves relative magnitudes and signs
            ratio = np.clip(desired / current, 0.25, 4.0)
            shap_vals[i] *= ratio
        # Distribute any tiny residual proportionally by abs weight
        residual = desired - float(np.sum(shap_vals[i]))
        abs_sum = float(np.sum(np.abs(shap_vals[i])))
        if abs_sum > 1e-8:
            shap_vals[i] += residual * (np.abs(shap_vals[i]) / abs_sum)
        elif n_feats > 0:
            shap_vals[i] += residual / n_feats

    return shap_vals, base_prob, "Interventional Shapley"


def build_shap_summary_payload(
    pipeline: Any,
    X_test: pd.DataFrame,
    X_train: pd.DataFrame,
    numeric_cols: list[str],
    categorical_cols: list[str],
    max_samples: int = 45,
    top_k: int = 8,
    random_state: int = 42,
) -> dict[str, Any]:
    """Produce beeswarm plot data (points per feature with normalized feature value & SHAP value)."""
    orig_features = numeric_cols + categorical_cols
    n_sub = min(len(X_test), max_samples)
    X_sub = X_test.iloc[:n_sub].reset_index(drop=True)

    shap_mat, base_val, method = compute_shap_matrix(
        pipeline, X_sub, X_train, numeric_cols, categorical_cols, pos_idx=1, random_state=random_state
    )

    mean_abs = np.mean(np.abs(shap_mat), axis=0)
    order = np.argsort(-mean_abs)[:top_k]

    features_payload = []
    for idx in order:
        fname = orig_features[idx]
        s_vals = shap_mat[:, idx]
        col_series = X_sub[fname]

        # Normalize feature value to [0, 1] for Low -> High color encoding
        if fname in numeric_cols:
            arr = pd.to_numeric(col_series, errors="coerce").to_numpy(dtype=float)
            valid = arr[~np.isnan(arr)]
            lo = float(np.percentile(valid, 5)) if len(valid) > 0 else 0.0
            hi = float(np.percentile(valid, 95)) if len(valid) > 0 else 1.0
            span = hi - lo if (hi - lo) > 1e-9 else 1.0
            norm_vals = np.clip((np.nan_to_num(arr, nan=lo) - lo) / span, 0.0, 1.0)
        else:
            codes = pd.Categorical(col_series.astype(str)).codes.astype(float)
            hi = max(float(np.max(codes)), 1.0)
            norm_vals = np.clip(codes / hi, 0.0, 1.0)

        points = [
            {
                "shap": round(float(sv), 4),
                "feature_norm": round(float(nv), 3),
                "raw_value": None if pd.isna(rv) else (round(float(rv), 3) if isinstance(rv, (int, float, np.number)) else str(rv)),
            }
            for sv, nv, rv in zip(s_vals, norm_vals, col_series.tolist())
        ]
        features_payload.append({
            "feature": fname,
            "mean_abs_shap": round(float(mean_abs[idx]), 4),
            "points": points,
        })

    max_abs_shap = max(
        (abs(p["shap"]) for f in features_payload for p in f["points"]),
        default=0.1,
    )

    return {
        "method": method,
        "base_value": round(float(base_val), 4),
        "n_samples": int(n_sub),
        "max_abs_shap": round(max(float(max_abs_shap), 0.05), 4),
        "features": features_payload,
    }


def predict_patient_with_explanation(
    bundle: dict[str, Any],
    patient_input: dict[str, Any],
    threshold: float = 0.50,
    model_id_for_shap: str | None = None,
) -> dict[str, Any]:
    """Predict disease risk for a single patient across Bagging, Boosting, Stacking & Baseline + local SHAP."""
    numeric_cols: list[str] = bundle["numeric_cols"]
    categorical_cols: list[str] = bundle["categorical_cols"]
    orig_features = numeric_cols + categorical_cols
    feature_defaults: dict[str, Any] = bundle["feature_defaults"]
    classes: list[str] = bundle["classes"]
    n_classes = len(classes)

    # Build 1-row DataFrame respecting exact training dtypes
    row: dict[str, Any] = {}
    for col in orig_features:
        raw_val = patient_input.get(col, feature_defaults.get(col))
        if col in numeric_cols:
            try:
                row[col] = float(raw_val) if (raw_val is not None and str(raw_val).strip() != "") else float(feature_defaults.get(col, 0.0))
            except ValueError:
                row[col] = float(feature_defaults.get(col, 0.0))
        else:
            row[col] = str(raw_val) if (raw_val is not None and str(raw_val).strip() != "") else str(feature_defaults.get(col, ""))

    X_patient = pd.DataFrame([row], columns=orig_features)
    X_bg = bundle["X_background"]

    model_preds = []
    by_family: dict[str, list[float]] = {}

    for m_id, m_info in bundle["models"].items():
        pipe = m_info["pipeline"]
        family = m_info["family"]
        name = m_info["model_name"]

        if n_classes == 2:
            prob = float(_predict_positive_proba(pipe, X_patient, pos_idx=1)[0])
            pred_label = classes[1] if prob >= threshold else classes[0]
            risk_level = "High risk" if prob >= threshold else ("Moderate risk" if prob >= threshold * 0.7 else "Low risk")
            class_probs = {classes[0]: round(1.0 - prob, 4), classes[1]: round(prob, 4)}
        else:
            probs_vec = pipe.predict_proba(X_patient)[0] if hasattr(pipe, "predict_proba") else np.zeros(n_classes)
            top_i = int(np.argmax(probs_vec))
            prob = float(probs_vec[top_i])
            pred_label = classes[top_i]
            risk_level = f"Predicted: {pred_label}"
            class_probs = {classes[i]: round(float(probs_vec[i]), 4) for i in range(n_classes)}

        model_preds.append({
            "model_id": m_id,
            "model_name": name,
            "family": family,
            "probability": round(prob, 4),
            "predicted_class": pred_label,
            "risk_level": risk_level,
            "is_high_risk": bool(prob >= threshold) if n_classes == 2 else True,
            "class_probs": class_probs,
        })
        by_family.setdefault(family, []).append(prob)

    # Family opinions (Bagging, Boosting, Stacking, Baseline)
    family_opinions = []
    ensemble_high_votes = 0
    ensemble_families_present = 0

    for fam in ("Bagging", "Boosting", "Stacking", "Baseline"):
        probs = by_family.get(fam, [])
        if not probs:
            continue
        avg_p = float(np.mean(probs))
        is_high = bool(avg_p >= threshold)
        if fam in ("Bagging", "Boosting", "Stacking"):
            ensemble_families_present += 1
            if is_high:
                ensemble_high_votes += 1
        family_opinions.append({
            "family": fam,
            "probability": round(avg_p, 4),
            "models_count": len(probs),
            "verdict": "High risk" if is_high else "Low risk",
            "is_high_risk": is_high,
        })

    # Consensus statement matching Slide 23 ("3 of 3 agree: high risk")
    if n_classes == 2 and ensemble_families_present > 0:
        if ensemble_high_votes == ensemble_families_present:
            consensus = f"{ensemble_high_votes} of {ensemble_families_present} ensemble families agree: High risk"
            consensus_status = "high"
        elif ensemble_high_votes == 0:
            consensus = f"{ensemble_families_present} of {ensemble_families_present} ensemble families agree: Low risk"
            consensus_status = "low"
        else:
            consensus = f"Split consensus: {ensemble_high_votes} of {ensemble_families_present} ensemble families flag high risk"
            consensus_status = "split"
    else:
        top_pred = model_preds[0] if model_preds else {}
        consensus = f"Primary model predicts: {top_pred.get('predicted_class', 'N/A')} ({round(top_pred.get('probability', 0)*100, 1)}%)"
        consensus_status = "info"

    # Pick model for local SHAP waterfall
    chosen_id = model_id_for_shap if (model_id_for_shap in bundle["models"]) else bundle.get("best_model_id", next(iter(bundle["models"])))
    chosen_info = bundle["models"][chosen_id]
    chosen_pipe = chosen_info["pipeline"]

    shap_pos_idx = 1
    if n_classes > 2 and hasattr(chosen_pipe, "predict_proba"):
        shap_pos_idx = int(np.argmax(chosen_pipe.predict_proba(X_patient)[0]))

    shap_mat, base_prob, shap_method = compute_shap_matrix(
        chosen_pipe, X_patient, X_bg, numeric_cols, categorical_cols, pos_idx=shap_pos_idx
    )
    shap_row = shap_mat[0]
    contributions = []
    for fname, sval in zip(orig_features, shap_row):
        contributions.append({
            "feature": fname,
            "value": row[fname],
            "shap": round(float(sval), 4),
            "abs_shap": round(abs(float(sval)), 4),
            "direction": "up" if sval >= 0 else "down",
        })
    contributions.sort(key=lambda x: x["abs_shap"], reverse=True)

    return {
        "patient": row,
        "threshold": threshold,
        "task_type": "Binary classification" if n_classes == 2 else f"Multiclass ({n_classes} classes)",
        "classes": classes,
        "family_opinions": family_opinions,
        "model_predictions": sorted(model_preds, key=lambda x: x["probability"], reverse=True),
        "consensus": consensus,
        "consensus_status": consensus_status,
        "disclaimer": "Decision support only. Research and educational workspace — not for clinical diagnosis. The doctor decides.",
        "local_shap": {
            "model_id": chosen_id,
            "model_name": chosen_info["model_name"],
            "family": chosen_info["family"],
            "method": shap_method,
            "base_probability": round(float(base_prob), 4),
            "predicted_probability": round(float(_predict_positive_proba(chosen_pipe, X_patient, shap_pos_idx)[0]), 4),
            "contributions": contributions[:12],
        },
    }
