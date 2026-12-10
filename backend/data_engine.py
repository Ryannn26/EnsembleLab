"""Universal clinical dataset parser, profiler, and data-quality auditor.

Supports CSV, TSV, UCI headerless .data files, Weka .arff files, and .zip
archives containing any of those formats — uploaded dynamically by the user.
"""

from __future__ import annotations

import csv
import io
import re
import zipfile
from typing import Any

import numpy as np
import pandas as pd
from scipy.io import arff as scipy_arff

from backend.config import (
    LEAKAGE_OR_ID_PATTERNS,
    MISSING_TOKENS,
    ZERO_AS_MISSING_CANDIDATES,
)

# Common target column name hints across medical benchmark datasets
TARGET_NAME_HINTS = {
    "target", "class", "outcome", "disease", "diagnosis", "dx",
    "classification", "death_event", "diabetic", "diabetes", "diabetes_binary",
    "readmitted", "liver_status", "cancer", "status", "label", "y",
    "raintomorrow", "selector", "skin_class", "num"
}

# Standard clinical header names for well-known headerless UCI files (optional auto-labeling)
HEADERLESS_SIGNATURES = {
    (11, "ilpd"): [
        "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
        "Alkaline_Phosphotase", "Alamine_Aminotransferase",
        "Aspartate_Aminotransferase", "Total_Protiens", "Albumin",
        "Albumin_and_Globulin_Ratio", "Liver_Status"
    ],
    (14, "cleveland"): [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "disease"
    ],
    (7, "bupa"): [
        "mcv", "alkphos", "sgpt", "sgot", "gammagt", "drinks", "selector"
    ],
    (35, "dermatology"): [
        "erythema", "scaling", "definite_borders", "itching", "koebner_phenomenon",
        "polygonal_papules", "follicular_papules", "oral_mucosal_involvement",
        "knee_and_elbow_involvement", "scalp_involvement", "family_history",
        "melanin_incontinence", "eosinophils_in_the_infiltrate", "pnl_infiltrate",
        "fibrosis_of_the_papillary_dermis", "exocytosis", "acanthosis",
        "hyperkeratosis", "parakeratosis", "clubbing_of_the_rete_ridges",
        "elongation_of_the_rete_ridges", "thinning_of_the_suprapapillary_epidermis",
        "spongiform_pustule", "munro_microabcess", "focal_hypergranulosis",
        "disappearance_of_the_granular_layer", "vacuolisation_and_damage_of_basal_layer",
        "spongiosis", "saw_tooth_appearance_of_retes", "follicular_horn_plug",
        "perifollicular_parakeratosis", "inflammatory_monoluclear_inflitrate",
        "band_like_infiltrate", "age", "class"
    ],
}


def inspect_zip_entries(raw_bytes: bytes) -> list[dict[str, Any]]:
    """List tabular entries inside an uploaded .zip archive."""
    entries: list[dict[str, Any]] = []
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name_lower = info.filename.lower()
            if name_lower.endswith((".csv", ".tsv", ".data", ".arff", ".txt")):
                # Skip documentation / readme / index files
                base = info.filename.split("/")[-1].lower()
                if any(skip in base for skip in ("readme", "index", "names", "warning", "note", "cost", "bak", "ask-", ".mod")):
                    continue
                if info.file_size == 0:
                    continue
                entries.append({
                    "path": info.filename,
                    "name": info.filename.split("/")[-1],
                    "size_bytes": info.file_size,
                    "priority": _zip_entry_priority(name_lower, info.file_size),
                })
    entries.sort(key=lambda e: (-e["priority"], e["size_bytes"]))
    return entries


def _zip_entry_priority(name_lower: str, size_bytes: int) -> int:
    score = 0
    if name_lower.endswith(".csv"):
        score += 50
    elif "processed." in name_lower and name_lower.endswith(".data"):
        score += 45
    elif name_lower.endswith(".arff"):
        score += 40
    elif name_lower.endswith(".data"):
        score += 30
    if "cleveland" in name_lower and "processed" in name_lower:
        score += 10
    if "metadata" in name_lower:
        score += 15
    if "hmnist" in name_lower:
        score -= 20  # prefer metadata CSV over giant pixel matrices by default
    if size_bytes > 50_000_000:
        score -= 25
    return score


def _decode_bytes(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "latin-1", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _detect_delimiter(sample_lines: list[str]) -> str:
    sample = "\n".join(sample_lines[:15])
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except Exception:
        pass
    counts = {d: sum(line.count(d) for line in sample_lines[:10]) for d in (",", ";", "\t", " ")}
    best = max(counts, key=counts.get)
    return best if counts[best] > 0 else ","


def _looks_like_header(first_row: list[str], second_row: list[str] | None) -> bool:
    """Heuristic to distinguish a real header row from numeric/data values."""
    if not first_row:
        return True
    cleaned = [str(x).strip().strip('"').strip("'") for x in first_row]
    # Check if every non-empty token in first row is numeric or '?' or single-word categorical data
    num_count = 0
    non_empty = 0
    for tok in cleaned:
        if tok == "":
            continue
        non_empty += 1
        try:
            float(tok)
            num_count += 1
        except ValueError:
            if tok in ("?", "Male", "Female", "Yes", "No", "Positive", "Negative"):
                num_count += 1
    if non_empty > 0 and (num_count / non_empty) >= 0.55:
        return False
    # Also check if all tokens look like identifiers/names
    if second_row:
        sec_num = 0
        for tok in second_row:
            try:
                float(str(tok).strip().strip('"'))
                sec_num += 1
            except ValueError:
                pass
        if num_count == 0 and sec_num > 0:
            return True
    return True


def _infer_headerless_names(ncols: int, filename: str) -> list[str]:
    low = filename.lower()
    if ncols == 11 and ("ilpd" in low or "liver" in low):
        return HEADERLESS_SIGNATURES[(11, "ilpd")]
    if ncols == 14 and any(k in low for k in ("cleveland", "hungarian", "switzerland", "va", "heart")):
        return HEADERLESS_SIGNATURES[(14, "cleveland")]
    if ncols == 7 and ("bupa" in low or "liver" in low):
        return HEADERLESS_SIGNATURES[(7, "bupa")]
    if ncols == 35 and "dermatology" in low:
        return HEADERLESS_SIGNATURES[(35, "dermatology")]
    names = [f"feature_{i + 1}" for i in range(ncols - 1)]
    names.append("target")
    return names


def parse_uploaded_file(
    filename: str,
    raw_bytes: bytes,
    zip_member: str | None = None,
    has_header: str = "auto",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Parse raw bytes from CSV/TSV/DATA/ARFF/ZIP into a clean DataFrame + parse info."""
    lower = filename.lower()
    effective_name = filename
    zip_entries: list[dict[str, Any]] = []

    if lower.endswith(".zip"):
        zip_entries = inspect_zip_entries(raw_bytes)
        if not zip_entries:
            raise ValueError("No supported tabular files (.csv, .data, .arff) found inside this ZIP archive.")
        chosen = zip_member if (zip_member and any(e["path"] == zip_member for e in zip_entries)) else zip_entries[0]["path"]
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            raw_bytes = zf.read(chosen)
        effective_name = chosen.split("/")[-1]
        lower = effective_name.lower()

    text = _decode_bytes(raw_bytes)

    # Weka ARFF format
    if lower.endswith(".arff") or text.lstrip().lower().startswith("@relation"):
        data_arr, meta = scipy_arff.loadarff(io.StringIO(text))
        df = pd.DataFrame(data_arr)
        for col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].apply(
                    lambda v: v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else v
                )
        # Rename generic numeric column names like '0', '1', ... if all digits
        if all(re.fullmatch(r"\d+", str(c)) for c in df.columns):
            cols = [f"feature_{i + 1}" for i in range(len(df.columns) - 1)] + ["target"]
            df.columns = cols
        elif "Class" in df.columns or "class" in df.columns:
            pass
        parse_info = {
            "source_file": effective_name,
            "format": "ARFF",
            "delimiter": ",",
            "header_detected": True,
            "zip_entries": zip_entries,
        }
        return _clean_loaded_dataframe(df), parse_info

    # Delimited text (.csv, .tsv, .data, .txt)
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        raise ValueError("Uploaded file has fewer than 2 non-empty rows.")

    delim = _detect_delimiter(lines)
    reader = csv.reader(lines[:5], delimiter=delim)
    sample_rows = list(reader)
    first_row = sample_rows[0] if sample_rows else []
    second_row = sample_rows[1] if len(sample_rows) > 1 else None

    if has_header == "yes":
        use_header = True
    elif has_header == "no":
        use_header = False
    else:
        use_header = _looks_like_header(first_row, second_row)

    read_kwargs: dict[str, Any] = {
        "na_values": MISSING_TOKENS,
        "keep_default_na": True,
        "on_bad_lines": "skip",
    }
    if delim == " ":
        read_kwargs["sep"] = r"\s+"
        read_kwargs["engine"] = "python"
    else:
        read_kwargs["sep"] = delim

    if use_header:
        df = pd.read_csv(io.StringIO(text), header=0, **read_kwargs)
    else:
        df = pd.read_csv(io.StringIO(text), header=None, **read_kwargs)
        df.columns = _infer_headerless_names(df.shape[1], f"{filename}_{effective_name}")

    parse_info = {
        "source_file": effective_name,
        "format": effective_name.split(".")[-1].upper() if "." in effective_name else "CSV",
        "delimiter": delim,
        "header_detected": use_header,
        "zip_entries": zip_entries,
    }
    return _clean_loaded_dataframe(df), parse_info


def _clean_loaded_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace from headers & strings and normalize common missing strings."""
    df = df.copy()
    # Deduplicate / clean column names
    clean_cols: list[str] = []
    seen: dict[str, int] = {}
    for idx, c in enumerate(df.columns):
        name = str(c).strip()
        if not name or name.lower().startswith("unnamed:"):
            name = f"unnamed_{idx}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 0
        clean_cols.append(name)
    df.columns = clean_cols

    # Strip whitespace on string columns and turn missing tokens into NaN
    # (handles both pandas 2.x object/string and pandas 3.x str dtypes)
    for col in df.columns:
        if df[col].dtype == object or pd.api.types.is_string_dtype(df[col]):
            orig_na = df[col].isna()
            s = df[col].astype(str).str.strip()
            s = s.mask(orig_na, np.nan)
            s = s.replace({tok: np.nan for tok in MISSING_TOKENS})
            s = s.replace({"nan": np.nan, "None": np.nan, "<NA>": np.nan})
            # Attempt numeric coercion if almost all non-null values are numeric
            non_null = s.dropna()
            if len(non_null) > 0:
                coerced = pd.to_numeric(non_null, errors="coerce")
                if coerced.notna().mean() > 0.95:
                    df[col] = pd.to_numeric(s, errors="coerce")
                else:
                    df[col] = s
            else:
                df[col] = s
    return df


def suggest_target_column(df: pd.DataFrame) -> str:
    """Recommend the most likely target column."""
    # Check exact hint match from right to left (targets are usually last)
    for col in reversed(df.columns.tolist()):
        if col.strip().lower() in TARGET_NAME_HINTS:
            return col
    # Otherwise prefer last column with low cardinality (2..15 unique values)
    for col in reversed(df.columns.tolist()):
        nu = df[col].nunique(dropna=True)
        if 2 <= nu <= 15:
            return col
    return df.columns[-1]


def suggest_category(filename: str, columns: list[str]) -> str:
    text = (filename + " " + " ".join(columns)).lower()
    if any(k in text for k in ("heart", "cleveland", "hungarian", "switzerland", "thalach", "ejection_fraction", "chest pain")):
        return "Heart"
    if any(k in text for k in ("liver", "ilpd", "bilirubin", "bupa", "cirrhosis", "hepatitis")):
        return "Liver"
    if any(k in text for k in ("diabet", "glucose", "insulin", "polyuria", "retinopathy", "messidor")):
        return "Diabetes"
    if any(k in text for k in ("kidney", "ckd", "urea", "creatinine", "osmo", "rbcc", "wbcc")):
        return "Kidney"
    if any(k in text for k in ("skin", "dermat", "ham10000", "isic", "lesion", "erythema")):
        return "Skin Cancer"
    return "Other"


def detect_leakage_and_id_columns(df: pd.DataFrame, target_col: str) -> list[dict[str, str]]:
    """Identify ID columns, unnamed indices, constant columns, and potential data-leakage columns."""
    flagged: list[dict[str, str]] = []
    n = len(df)
    for col in df.columns:
        if col == target_col:
            continue
        low = col.strip().lower()
        nunique = int(df[col].nunique(dropna=True))
        if low in LEAKAGE_OR_ID_PATTERNS or low.startswith("unnamed_"):
            reason = "Follow-up / potential post-event leakage variable" if "time" in low else "Identifier / index column (not a clinical predictor)"
            flagged.append({"column": col, "reason": reason, "severity": "high"})
        elif nunique <= 1:
            flagged.append({"column": col, "reason": "Constant column (zero variance)", "severity": "medium"})
        elif n >= 50 and (df[col].dtype == object or pd.api.types.is_string_dtype(df[col])) and nunique / n > 0.9:
            flagged.append({"column": col, "reason": "High-cardinality string identifier (>90% unique)", "severity": "high"})
        elif low.endswith("_id") or low.endswith("id") and nunique / max(n, 1) > 0.85:
            flagged.append({"column": col, "reason": "Near-unique ID column", "severity": "high"})
    return flagged


def detect_zero_coded_missing(df: pd.DataFrame, target_col: str) -> list[dict[str, Any]]:
    """Detect clinical measurement columns where 0 likely encodes a missing value (e.g., Pima Diabetes)."""
    findings: list[dict[str, Any]] = []
    for col in df.columns:
        if col == target_col:
            continue
        if col.strip().lower() in ZERO_AS_MISSING_CANDIDATES and pd.api.types.is_numeric_dtype(df[col]):
            zero_count = int((df[col] == 0).sum())
            if zero_count > 0:
                findings.append({
                    "column": col,
                    "zero_count": zero_count,
                    "zero_pct": round(zero_count / max(len(df), 1) * 100, 1),
                })
    return findings


def profile_dataset(
    df: pd.DataFrame,
    dataset_id: str,
    name: str,
    category: str,
    source: str,
    target_col: str,
    drop_columns: list[str] | None = None,
    binarize_target: bool = False,
    positive_label: str | None = None,
    description: str = "",
    created_at: str = "",
) -> dict[str, Any]:
    """Compute comprehensive metadata, data-quality audit, column schema, class balance, correlations, and preview."""
    drop_set = set(drop_columns or [])
    drop_set.discard(target_col)
    active_cols = [c for c in df.columns if c not in drop_set]
    work = df[active_cols].copy()

    # Target series inspection
    y_raw = work[target_col].dropna()
    if binarize_target and pd.api.types.is_numeric_dtype(work[target_col]):
        y_eval = (work[target_col] > 0).astype(int)
    else:
        y_eval = work[target_col]

    value_counts = y_eval.dropna().value_counts()
    n_classes = int(len(value_counts))
    task_type = "Binary classification" if n_classes == 2 else f"Multiclass ({n_classes} classes)"

    # Class distribution list
    total_valid_y = int(value_counts.sum())
    class_dist = []
    for label, cnt in value_counts.items():
        class_dist.append({
            "label": str(label),
            "count": int(cnt),
            "pct": round(int(cnt) / max(total_valid_y, 1) * 100, 1),
        })

    # Determine imbalance ratio (minority / majority)
    imbalance_ratio = 1.0
    is_imbalanced = False
    if len(class_dist) >= 2:
        min_cnt = min(c["count"] for c in class_dist)
        max_cnt = max(c["count"] for c in class_dist)
        imbalance_ratio = round(min_cnt / max(max_cnt, 1), 3)
        minority_pct = min(c["pct"] for c in class_dist)
        is_imbalanced = minority_pct < 38.0

    # Missing stats
    n_rows = int(len(work))
    feature_cols = [c for c in work.columns if c != target_col]
    n_features = len(feature_cols)
    total_cells = max(n_rows * len(work.columns), 1)
    missing_cells = int(work.isna().sum().sum())
    rows_with_missing = int(work.isna().any(axis=1).sum())
    missing_pct = round(missing_cells / total_cells * 100, 2)
    rows_missing_pct = round(rows_with_missing / max(n_rows, 1) * 100, 1)
    duplicate_rows = int(work.duplicated().sum())

    # Column info + outlier count (IQR method for numeric features)
    columns_info = []
    numeric_feature_cols = []
    categorical_feature_cols = []
    total_outlier_cells = 0

    for col in work.columns:
        s = work[col]
        is_num = bool(pd.api.types.is_numeric_dtype(s))
        miss_cnt = int(s.isna().sum())
        miss_p = round(miss_cnt / max(n_rows, 1) * 100, 1)
        nunique = int(s.nunique(dropna=True))

        role = "Target" if col == target_col else ("Numeric" if is_num else "Categorical")
        if col != target_col:
            if is_num:
                numeric_feature_cols.append(col)
            else:
                categorical_feature_cols.append(col)

        stats: dict[str, Any] = {}
        outlier_cnt = 0
        if is_num:
            clean_s = s.dropna()
            if len(clean_s) > 0:
                q1 = float(clean_s.quantile(0.25))
                q3 = float(clean_s.quantile(0.75))
                iqr = q3 - q1
                if iqr > 0:
                    outlier_cnt = int(((clean_s < q1 - 1.5 * iqr) | (clean_s > q3 + 1.5 * iqr)).sum())
                    total_outlier_cells += outlier_cnt
                stats = {
                    "min": round(float(clean_s.min()), 3),
                    "mean": round(float(clean_s.mean()), 3),
                    "median": round(float(clean_s.median()), 3),
                    "max": round(float(clean_s.max()), 3),
                    "std": round(float(clean_s.std(ddof=0)), 3),
                }
        else:
            top_vals = s.dropna().astype(str).value_counts().head(5).index.tolist()
            stats = {"top_values": top_vals}

        columns_info.append({
            "name": col,
            "dtype": "numeric" if is_num else "categorical",
            "raw_dtype": str(s.dtype),
            "role": role,
            "unique": nunique,
            "missing_count": miss_cnt,
            "missing_pct": miss_p,
            "outlier_count": outlier_cnt,
            "stats": stats,
        })

    # Top feature correlations with encoded target (for numeric features)
    correlations = []
    try:
        y_codes = pd.Categorical(y_eval).codes.astype(float)
        y_series = pd.Series(y_codes, index=work.index)
        for col in numeric_feature_cols:
            pair = pd.concat([work[col], y_series], axis=1).dropna()
            if len(pair) > 5 and pair.iloc[:, 0].std() > 0 and pair.iloc[:, 1].std() > 0:
                corr = float(pair.iloc[:, 0].corr(pair.iloc[:, 1]))
                if not np.isnan(corr):
                    correlations.append({"feature": col, "correlation": round(corr, 3), "abs_corr": round(abs(corr), 3)})
        correlations.sort(key=lambda x: x["abs_corr"], reverse=True)
    except Exception:
        pass

    leakage_warnings = detect_leakage_and_id_columns(work, target_col)
    zero_missing_warnings = detect_zero_coded_missing(work, target_col)

    # Actionable checklist ("Before you train" card matching Figma)
    recommendations: list[str] = []
    if missing_cells > 0:
        recommendations.append(f"Impute {missing_cells:,} missing cells inside CV folds (median/mode).")
    if duplicate_rows > 0:
        recommendations.append(f"Remove {duplicate_rows:,} duplicate rows before train/test split to prevent leakage.")
    if zero_missing_warnings:
        cols_str = ", ".join(z["column"] for z in zero_missing_warnings[:3])
        recommendations.append(f"Zero-coded clinical values detected in {cols_str}; enable zero-to-NaN treatment if appropriate.")
    if categorical_feature_cols:
        recommendations.append(f"One-hot encode {len(categorical_feature_cols)} categorical feature(s) inside training folds only.")
    if is_imbalanced:
        recommendations.append("Class imbalance detected; prioritize Recall, F1, AUPRC and enable balanced class weights.")
    if leakage_warnings:
        cols_str = ", ".join(w["column"] for w in leakage_warnings[:3])
        recommendations.append(f"Potential ID/leakage columns detected ({cols_str}); review before training.")
    if not recommendations:
        recommendations.append("Clean tabular schema ready for stratified cross-validation and ensemble benchmarking.")

    # Preview rows (first 10 rows)
    preview_df = work.head(10).where(pd.notna(work.head(10)), None)
    preview_rows = preview_df.to_dict(orient="records")

    # Summary string for Negative / Positive on binary tasks
    if n_classes == 2:
        balance_summary = f"{class_dist[0]['count']} / {class_dist[1]['count']}"
        balance_label = f"{class_dist[0]['label']} / {class_dist[1]['label']}"
    else:
        balance_summary = f"{n_classes} classes"
        balance_label = "Multiclass target"

    return {
        "id": dataset_id,
        "name": name,
        "category": category,
        "source": source,
        "description": description or f"Uploaded {category.lower()} dataset ({n_rows:,} records, {n_features} input features).",
        "status": "Available",
        "created_at": created_at,
        "records": n_rows,
        "features": n_features,
        "numeric_features": len(numeric_feature_cols),
        "categorical_features": len(categorical_feature_cols),
        "target_column": target_col,
        "binarize_target": bool(binarize_target),
        "positive_label": positive_label or (class_dist[-1]["label"] if n_classes == 2 else None),
        "drop_columns": sorted(list(drop_set)),
        "task_type": task_type,
        "n_classes": n_classes,
        "class_distribution": class_dist,
        "balance_summary": balance_summary,
        "balance_label": balance_label,
        "is_imbalanced": is_imbalanced,
        "imbalance_ratio": imbalance_ratio,
        "missing_cells": missing_cells,
        "missing_pct": missing_pct,
        "rows_with_missing": rows_with_missing,
        "rows_missing_pct": rows_missing_pct,
        "duplicate_rows": duplicate_rows,
        "outlier_cells": total_outlier_cells,
        "leakage_warnings": leakage_warnings,
        "zero_missing_warnings": zero_missing_warnings,
        "recommendations": recommendations,
        "top_correlations": correlations[:10],
        "columns_info": columns_info,
        "preview_columns": work.columns.tolist(),
        "preview_rows": preview_rows,
    }
