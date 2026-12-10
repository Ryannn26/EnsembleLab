"""Centralized experiment protocol configuration for EnsembleLab.

All datasets, models, cross-validation defaults, and metrics live in one
configuration module so every model is evaluated under the exact same rules.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
WORKSPACE_DIR = BASE_DIR / "workspace_data"
DATASETS_DIR = WORKSPACE_DIR / "datasets"
EXPERIMENTS_DIR = WORKSPACE_DIR / "experiments"
MODELS_DIR = WORKSPACE_DIR / "models"
SETTINGS_FILE = WORKSPACE_DIR / "settings.json"

for _d in (WORKSPACE_DIR, DATASETS_DIR, EXPERIMENTS_DIR, MODELS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DEFAULT_SETTINGS = {
    "workspace_name": "EnsembleLab",
    "researcher_name": "EnsembleLab Team",
    "researcher_role": "ML Research Group",
    "team_members": [
        "Abdou Touiti",
        "Ibrahim Zerzeri",
        "Souleima Rebai",
        "Med Habibi",
        "Adem ben Chiboub",
        "Rayen El Ayech",
    ],
    "default_seed": 42,
    "default_test_size": 0.20,
    "default_cv_folds": 5,
    "default_cv_repeats": 2,
    "default_imbalance_strategy": "balanced",
    "timezone": "UTC",
}

DISEASE_CATEGORIES = [
    "Heart",
    "Liver",
    "Diabetes",
    "Kidney",
    "Skin Cancer",
    "Other",
]

EVALUATION_METRICS = [
    {"id": "accuracy", "label": "Accuracy", "short": "ACC", "format": "percent"},
    {"id": "precision", "label": "Precision", "short": "PREC", "format": "percent"},
    {"id": "recall", "label": "Recall", "short": "RECALL", "format": "percent"},
    {"id": "f1", "label": "F1-score", "short": "F1", "format": "percent"},
    {"id": "roc_auc", "label": "ROC-AUC", "short": "ROC-AUC", "format": "decimal"},
    {"id": "auprc", "label": "AUPRC", "short": "AUPRC", "format": "decimal"},
]

# Complete algorithm registry covering all 15 Mahajan et al. (2024) ensemble
# variants + Logistic Regression baseline (16 total models).
ALGORITHM_CATALOG = [
    # Baselines / Bagging group (matches Figma Screen 3 layout + Logistic Regression)
    {
        "id": "logistic_regression",
        "name": "Logistic Regression",
        "family": "Baseline",
        "ui_group": "Bagging",
        "default_selected": True,
        "description": "Linear baseline classifier with L2 regularization.",
    },
    {
        "id": "decision_tree",
        "name": "Decision Tree",
        "family": "Baseline",
        "ui_group": "Bagging",
        "default_selected": True,
        "description": "Single CART decision tree baseline for interpretability.",
    },
    {
        "id": "classical_bagging",
        "name": "Classical Bagging",
        "family": "Bagging",
        "ui_group": "Bagging",
        "default_selected": False,
        "description": "Bootstrap aggregating over unpruned decision trees.",
    },
    {
        "id": "random_forest",
        "name": "Random Forest",
        "family": "Bagging",
        "ui_group": "Bagging",
        "default_selected": True,
        "description": "Bagged trees with random feature subset splits.",
    },
    {
        "id": "extra_trees",
        "name": "Extra Trees",
        "family": "Bagging",
        "ui_group": "Bagging",
        "default_selected": True,
        "description": "Extremely randomized trees reducing variance.",
    },
    {
        "id": "dagging",
        "name": "Dagging",
        "family": "Bagging",
        "ui_group": "Bagging",
        "default_selected": False,
        "description": "Disjoint-partition ensemble voting across stratified subsets.",
    },
    {
        "id": "random_subspace",
        "name": "Random Subspace",
        "family": "Bagging",
        "ui_group": "Bagging",
        "default_selected": False,
        "description": "Feature-bagging ensemble trained on random feature subspaces.",
    },
    # Boosting group (6 algorithms)
    {
        "id": "classical_boosting",
        "name": "Classical Boosting",
        "family": "Boosting",
        "ui_group": "Boosting",
        "default_selected": False,
        "description": "Stage-wise Gradient Boosted Decision Trees (GBDT).",
    },
    {
        "id": "adaboost",
        "name": "AdaBoost",
        "family": "Boosting",
        "ui_group": "Boosting",
        "default_selected": True,
        "description": "Adaptive boosting reweighting misclassified samples.",
    },
    {
        "id": "catboost",
        "name": "CatBoost",
        "family": "Boosting",
        "ui_group": "Boosting",
        "default_selected": False,
        "description": "Regularized symmetric-style gradient boosting (HistGB when catboost wheel unavailable).",
    },
    {
        "id": "xgboost",
        "name": "XGBoost",
        "family": "Boosting",
        "ui_group": "Boosting",
        "default_selected": True,
        "description": "Regularized second-order gradient boosting trees.",
    },
    {
        "id": "lightgbm",
        "name": "LightGBM",
        "family": "Boosting",
        "ui_group": "Boosting",
        "default_selected": True,
        "description": "Leaf-wise histogram gradient boosting machine.",
    },
    {
        "id": "logitboost",
        "name": "LogitBoost",
        "family": "Boosting",
        "ui_group": "Boosting",
        "default_selected": False,
        "description": "Additive logistic regression boosting over shallow trees.",
    },
    # Stacking group (3 algorithms)
    {
        "id": "classical_stacking",
        "name": "Classical Stacking",
        "family": "Stacking",
        "ui_group": "Stacking",
        "default_selected": True,
        "description": "Level-0 diverse learners (RF, XGBoost, Extra Trees) + Logistic judge.",
    },
    {
        "id": "two_level_stacking",
        "name": "Two-Level Stacking",
        "family": "Stacking",
        "ui_group": "Stacking",
        "default_selected": False,
        "description": "Cross-family base learners (RF, LightGBM, AdaBoost, LR) + GBDT judge.",
    },
    {
        "id": "multi_level_stacking",
        "name": "Multi-Level Stacking",
        "family": "Stacking",
        "ui_group": "Stacking",
        "default_selected": False,
        "description": "Hierarchical 3-tier stacked generalization (Level-0 -> Level-1 -> Meta-judge).",
    },
]

ALGORITHM_MAP = {a["id"]: a for a in ALGORITHM_CATALOG}

# Common missing-value tokens seen across UCI and Kaggle clinical datasets
MISSING_TOKENS = [
    "?", "NA", "N/A", "na", "n/a", "NaN", "nan", "null", "NULL", "None", "", " ", "  ", "\t"
]

# Known column names often carrying zero-coded missing measurements in clinical datasets
ZERO_AS_MISSING_CANDIDATES = {
    "glucose", "bloodpressure", "blood_pressure", "skinthickness",
    "skin_thickness", "insulin", "bmi", "cholesterol", "chol", "trestbps", "resting bp s"
}

# Known ID or post-outcome leakage column patterns
LEAKAGE_OR_ID_PATTERNS = {
    "id", "unnamed: 0", "unnamed:0", "index", "encounter_id", "patient_nbr",
    "patient_id", "lesion_id", "image_id", "time", "follow_up", "followup_time",
    "selector", "record_id"
}
