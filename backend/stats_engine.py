"""Statistical significance tests, RPI scoring, and model ranking analytics.

Implements:
- Friedman non-parametric test across repeated CV folds
- Pairwise Wilcoxon signed-rank tests with Holm-Bonferroni correction
- Relative Performance Index (RPI) across all 6 evaluation metrics (Mahajan et al., 2024)
- Metric win counts and ensemble family comparisons
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon

METRIC_KEYS = ["accuracy", "precision", "recall", "f1", "roc_auc", "auprc"]


def compute_rpi_and_wins(model_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Compute Relative Performance Index (RPI) and metric win counts for each model."""
    if not model_results:
        return model_results

    valid_metrics: dict[str, list[float]] = {}
    for m in METRIC_KEYS:
        vals = [r["test_metrics"].get(m) for r in model_results if r["test_metrics"].get(m) is not None]
        if vals:
            valid_metrics[m] = vals

    # Best score per metric (for win counting & highlighting)
    best_per_metric = {m: max(vals) for m, vals in valid_metrics.items()}
    min_per_metric = {m: min(vals) for m, vals in valid_metrics.items()}

    for r in model_results:
        rpi_terms = []
        wins = 0
        best_flags = {}
        for m, vals in valid_metrics.items():
            score = r["test_metrics"].get(m)
            if score is None:
                continue
            hi = best_per_metric[m]
            lo = min_per_metric[m]
            if hi - lo > 1e-12:
                rpi_terms.append((score - lo) / (hi - lo))
            else:
                rpi_terms.append(1.0)
            is_best = abs(score - hi) <= 1e-6
            best_flags[m] = is_best
            if is_best:
                wins += 1
        r["rpi_score"] = round(float(np.mean(rpi_terms)), 4) if rpi_terms else 0.0
        r["metric_wins"] = wins
        r["best_in_metric"] = best_flags

    return model_results


def compute_statistical_comparison(
    model_results: list[dict[str, Any]],
    metric: str = "f1",
) -> dict[str, Any]:
    """Run Friedman test and pairwise Wilcoxon signed-rank tests over CV fold scores."""
    eligible = []
    for r in model_results:
        fold_scores = r.get("cv_fold_scores", {}).get(metric)
        if fold_scores and len(fold_scores) >= 3:
            eligible.append((r["model_id"], r["model_name"], r["family"], np.asarray(fold_scores, dtype=float)))

    if len(eligible) < 2:
        return {
            "metric": metric,
            "applicable": False,
            "summary": "Select at least 2 models to compute statistical significance tests.",
            "friedman": None,
            "pairwise": [],
            "family_summary": _family_summary(model_results, metric),
        }

    # Align length to common number of folds
    min_len = min(len(e[3]) for e in eligible)
    eligible = [(mid, name, fam, arr[:min_len]) for (mid, name, fam, arr) in eligible]

    # Sort eligible by mean CV score descending
    eligible.sort(key=lambda x: float(np.mean(x[3])), reverse=True)
    top_id, top_name, top_fam, top_scores = eligible[0]

    friedman_result = None
    if len(eligible) >= 3:
        try:
            arrays = [e[3] for e in eligible]
            # Check if all arrays are identical (friedmanchisquare raises/returns nan)
            stacked = np.vstack(arrays)
            if np.allclose(stacked, stacked[0]):
                stat, pval = 0.0, 1.0
            else:
                stat, pval = friedmanchisquare(*arrays)
                if np.isnan(stat) or np.isnan(pval):
                    stat, pval = 0.0, 1.0
            is_sig = bool(pval < 0.05)
            friedman_result = {
                "statistic": round(float(stat), 4),
                "p_value": round(float(pval), 5),
                "significant": is_sig,
                "n_models": len(eligible),
                "n_folds": int(min_len),
                "verdict": (
                    f"Statistically significant difference across models (Friedman χ² = {stat:.2f}, p = {pval:.4f} < 0.05)."
                    if is_sig
                    else f"No statistically significant difference detected at α = 0.05 (Friedman χ² = {stat:.2f}, p = {pval:.4f})."
                ),
            }
        except Exception as exc:
            friedman_result = {
                "statistic": None,
                "p_value": None,
                "significant": False,
                "n_models": len(eligible),
                "n_folds": int(min_len),
                "verdict": f"Friedman test could not be computed ({exc}).",
            }
    else:
        # 2 models -> direct Wilcoxon test summary
        diff = top_scores - eligible[1][3]
        if np.allclose(diff, 0):
            stat, pval = 0.0, 1.0
        else:
            try:
                stat, pval = wilcoxon(top_scores, eligible[1][3], zero_method="wilcox")
            except Exception:
                stat, pval = 0.0, 1.0
        is_sig = bool(pval < 0.05)
        friedman_result = {
            "statistic": round(float(stat), 4),
            "p_value": round(float(pval), 5),
            "significant": is_sig,
            "n_models": 2,
            "n_folds": int(min_len),
            "verdict": (
                f"{top_name} significantly outperforms {eligible[1][1]} (Wilcoxon p = {pval:.4f} < 0.05)."
                if is_sig
                else f"Gap between {top_name} and {eligible[1][1]} is not statistically significant at α = 0.05 (p = {pval:.4f})."
            ),
        }

    # Pairwise Wilcoxon vs Top Model
    raw_pairs = []
    for mid, name, fam, scores in eligible[1:]:
        diff = top_scores - scores
        mean_diff = float(np.mean(diff))
        if np.allclose(diff, 0):
            pval = 1.0
        else:
            try:
                _, pval = wilcoxon(top_scores, scores, zero_method="wilcox")
                if np.isnan(pval):
                    pval = 1.0
            except Exception:
                pval = 1.0
        raw_pairs.append({
            "reference_model": top_name,
            "compared_model": name,
            "compared_model_id": mid,
            "compared_family": fam,
            "mean_diff": round(mean_diff, 4),
            "p_value": round(float(pval), 5),
        })

    # Holm-Bonferroni adjustment
    k = len(raw_pairs)
    indexed = sorted(enumerate(raw_pairs), key=lambda x: x[1]["p_value"])
    prev_adj = 0.0
    for rank, (orig_idx, item) in enumerate(indexed):
        adj = min(1.0, item["p_value"] * (k - rank))
        adj = max(adj, prev_adj)
        prev_adj = adj
        raw_pairs[orig_idx]["p_adjusted"] = round(float(adj), 5)
        raw_pairs[orig_idx]["significant"] = bool(item["p_value"] < 0.05)
        raw_pairs[orig_idx]["significant_holm"] = bool(adj < 0.05)

    return {
        "metric": metric,
        "applicable": True,
        "top_model": top_name,
        "top_model_id": top_id,
        "top_family": top_fam,
        "top_cv_mean": round(float(np.mean(top_scores)), 4),
        "top_cv_std": round(float(np.std(top_scores, ddof=0)), 4),
        "friedman": friedman_result,
        "pairwise": raw_pairs,
        "family_summary": _family_summary(model_results, metric),
    }


def _family_summary(model_results: list[dict[str, Any]], metric: str) -> list[dict[str, Any]]:
    by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in model_results:
        by_fam.setdefault(r["family"], []).append(r)

    summary = []
    for fam in ("Bagging", "Boosting", "Stacking", "Baseline"):
        items = by_fam.get(fam, [])
        if not items:
            continue
        test_vals = [x["test_metrics"].get(metric, 0.0) or 0.0 for x in items]
        cv_vals = [x["cv_metrics"].get(metric, {}).get("mean", 0.0) or 0.0 for x in items]
        best_item = max(items, key=lambda x: x["test_metrics"].get(metric, 0.0) or 0.0)
        summary.append({
            "family": fam,
            "count": len(items),
            "best_model": best_item["model_name"],
            "best_test_score": round(float(max(test_vals)), 4),
            "mean_test_score": round(float(np.mean(test_vals)), 4),
            "mean_cv_score": round(float(np.mean(cv_vals)), 4),
            "total_wins": sum(int(x.get("metric_wins", 0)) for x in items),
        })
    return summary
