# EnsembleLab — Prédiction de maladies & benchmark des méthodes d'ensemble

EnsembleLab est une application web (backend Python + frontend HTML/JS) qui compare **16 classifieurs** répartis en **4 familles** (Baselines, Bagging, Boosting, Stacking) sur des jeux de données médicaux. Tous les modèles passent par **le même protocole expérimental, sans fuite de données**. Les écarts de score viennent donc de l'algorithme, pas des données ni du découpage.

Le projet s'inspire de **Mahajan, Uddin, Hajati, Moni & Gide (2024)**, *Health and Technology*, doi:[10.1007/s12553-024-00835-w](https://doi.org/10.1007/s12553-024-00835-w), qui compare le bagging, le boosting et le stacking pour la prédiction de maladies.

> **Usage recherche et pédagogique uniquement.** L'application ne pose aucun diagnostic. *« Aide à la décision seulement. Le médecin décide. »*

---

## Sommaire

1. [Fonctionnalités](#fonctionnalités)
2. [Installation et lancement](#installation-et-lancement)
3. [Guide d'utilisation](#guide-dutilisation)
4. [Les 16 modèles](#les-16-modèles)
5. [Protocole expérimental](#protocole-expérimental-sans-fuite-de-données)
6. [Métriques et tests statistiques](#métriques-et-tests-statistiques)
7. [Focus : baselines et stacking](#focus--baselines-et-stacking)
8. [Résultats sur le jeu Dermatologie](#résultats-sur-le-jeu-dermatologie)
9. [Architecture du projet](#architecture-du-projet)
10. [Limites connues](#limites-connues)
11. [Équipe](#équipe)

---

## Fonctionnalités

- **Import de datasets** depuis l'interface : `.csv`, `.tsv`, `.data` (UCI sans en-tête), `.arff` (Weka) ou `.zip`. Détection automatique du séparateur, de l'en-tête et des valeurs manquantes (`?`, `NA`, vide…).
- **Audit qualité** de chaque dataset : valeurs manquantes, doublons, valeurs aberrantes, déséquilibre des classes, colonnes suspectes (identifiants, fuite de données), zéros cliniquement impossibles.
- **16 modèles** en 4 familles, sélectionnables à la carte.
- **Protocole équitable** : suppression des doublons avant le découpage, split stratifié 80/20, prétraitement dans un `Pipeline` scikit-learn, validation croisée stratifiée répétée, optimisation d'hyperparamètres optionnelle (GridSearchCV / RandomizedSearchCV).
- **6 métriques** : Accuracy, Precision, Recall, F1, ROC-AUC, AUPRC, en validation croisée (moyenne ± écart-type) et sur le jeu de test.
- **Preuve statistique** : test de Friedman, tests de Wilcoxon par paires avec correction de Holm-Bonferroni, indice RPI, nombre de victoires par métrique.
- **Explicabilité** : importance globale des variables, résumé SHAP (beeswarm), et un **prédicteur patient** qui donne l'avis de chaque famille de modèles et une explication SHAP locale.
- **Historique** des expériences, export CSV/JSON, et **rapport A4** prêt à imprimer en PDF.

---

## Installation et lancement

Prérequis : **Python 3.10 ou plus** (testé avec Python 3.12 et 3.13).

Dépendances (`requirements.txt`) : tornado, scikit-learn, xgboost, lightgbm, scipy, pandas, numpy, joblib.

### Option A — Windows avec Anaconda (le plus simple)

Double-cliquer sur **`run_anaconda.bat`**.

- **Au premier lancement** (3 à 5 minutes), le script crée un environnement conda séparé `ensemblelab` (Python 3.12, depuis conda-forge) et y installe les dépendances. L'installation Anaconda de base n'est pas modifiée.
- **Ensuite**, l'application démarre en quelques secondes et le navigateur s'ouvre sur http://127.0.0.1:8000.
- **Garder la fenêtre noire ouverte** : c'est le serveur. La fermer (ou Ctrl+C) arrête l'application.

Le script suppose qu'Anaconda est installé dans `%USERPROFILE%\anaconda3`.

### Option B — Windows avec Python classique

Double-cliquer sur **`run.bat`** après avoir installé les dépendances :

```bash
pip install -r requirements.txt
```

### Option C — Ligne de commande (Windows, macOS, Linux)

```bash
git clone https://github.com/Ryannn26/EnsembleLab.git
cd EnsembleLab
python -m venv .venv
# Windows : .venv\Scripts\activate    |    macOS/Linux : source .venv/bin/activate
pip install -r requirements.txt
python app.py --open
```

Puis ouvrir http://127.0.0.1:8000. Si le port 8000 est occupé, le serveur essaie 8001 à 8010 : l'adresse réelle s'affiche dans le terminal.

Variables d'environnement optionnelles : `PORT` (défaut 8000), `HOST` (défaut 127.0.0.1), `OPEN_BROWSER=1`.

> **CatBoost** est optionnel. Si le paquet `catboost` n'est pas installé, le modèle « CatBoost » utilise `HistGradientBoostingClassifier` de scikit-learn à la place. Pour le vrai CatBoost : `pip install catboost`.

---

## Guide d'utilisation

Le jeu **Dermatologie** (UCI) est déjà présent dans `workspace_data/datasets/`, il apparaît au premier lancement.

| Page | Ce qu'on y fait |
| --- | --- |
| **Overview** | Tableau de bord : datasets, expériences récentes, meilleurs scores. |
| **Datasets** | `+ Upload Dataset` : choisir un fichier, la **variable cible** (colonne à prédire), une catégorie de maladie, puis `Add Dataset to Workspace`. Chaque dataset affiche son audit qualité. |
| **Model Training** | Configurer une expérience : dataset, modèles, split train/test, nombre de folds × répétitions, graine aléatoire, gestion du déséquilibre, métrique principale, optimisation d'hyperparamètres. Puis `Run Experiment`. Environ 1 minute sans optimisation sur le jeu Dermatologie. |
| **Model Comparison** | Classement de tous les modèles sur le jeu de test (6 métriques, CV moyenne ± écart-type, RPI, victoires, temps). La section *Is the win real?* affiche Friedman et Wilcoxon + Holm. |
| **Performance Analytics** | Par modèle : matrice de confusion, courbes ROC et Précision–Rappel, scores par fold, résultats d'optimisation, importance des variables. En binaire, un curseur de seuil recalcule la matrice en direct. |
| **Explainability** | Importance globale, résumé SHAP, et **prédicteur patient** : charger un patient de test (ou saisir des valeurs), puis `Predict Risk & Explain`. |
| **Experiments History** | Toutes les expériences, export CSV/JSON, suppression. |
| **Research Report** | Rapport A4 en 5 sections (méthodologie, dataset, comparaison, évaluation, référence), téléchargeable en PDF. |
| **Settings** | Nom du chercheur, équipe, valeurs par défaut. `Clear workspace` efface tout. |

**Démo conseillée** : Model Training → cocher Logistic Regression, Decision Tree, les 3 stackings, Random Forest et XGBoost → `Run Experiment` → Model Comparison → Explainability.

---

## Les 16 modèles

| Famille | Modèles | Idée |
| --- | --- | --- |
| **Baselines (2)** | Logistic Regression, Decision Tree | Modèles simples de référence |
| **Bagging (5)** | Classical Bagging, Random Forest, Extra Trees, Dagging, Random Subspace | Plusieurs copies d'un même modèle entraînées en parallèle sur des échantillons différents, puis vote → réduit la **variance** |
| **Boosting (6)** | Classical Boosting (GBDT), AdaBoost, CatBoost*, XGBoost, LightGBM, LogitBoost** | Modèles entraînés en série, chacun corrige les erreurs du précédent → réduit le **biais** |
| **Stacking (3)** | Classical Stacking, Two-Level Stacking, Multi-Level Stacking | Modèles **différents** combinés par un **méta-modèle** qui apprend à qui faire confiance |

\* Repli sur HistGradientBoosting si `catboost` n'est pas installé. ** Implémenté avec `GradientBoostingClassifier` (perte logistique).

Deux implémentations sont faites maison, compatibles scikit-learn (`backend/ml_engine.py`) :

- **`DaggingClassifier`** : partitions disjointes et stratifiées des données, un arbre par partition, moyenne des probabilités.
- **`MultiLevelStackingClassifier`** : stacking à 3 niveaux (voir plus bas).

---

## Protocole expérimental (sans fuite de données)

Implémenté dans `run_benchmark_experiment()` (`backend/ml_engine.py`). Chaque modèle suit exactement les mêmes étapes :

1. **Suppression des doublons avant le découpage.** Un même patient dans l'entraînement et dans le test ferait « tricher » le modèle.
2. **Zéros → valeurs manquantes** (optionnel) pour les mesures cliniques où 0 est impossible (glucose, IMC, tension…).
3. **Encodage de la cible** (`LabelEncoder`). Les classes de moins de 3 exemples sont retirées, car la validation croisée stratifiée en a besoin.
4. **Suppression des colonnes texte** à plus de 40 modalités (le one-hot exploserait).
5. **Split stratifié 80/20**, graine 42. Le jeu de test n'est utilisé qu'à la toute fin.
6. **Prétraitement dans un `Pipeline`** : numérique → imputation par la médiane + `StandardScaler` ; catégoriel → imputation par la modalité la plus fréquente + one-hot. Il est réajusté sur la partie entraînement de chaque fold, donc la validation et le test n'influencent jamais l'imputation ni la normalisation.
7. **Optimisation d'hyperparamètres** (optionnelle) sur le jeu d'entraînement uniquement, avec une validation croisée interne à 3 folds.
8. **Validation croisée stratifiée répétée** (5 folds × 2 répétitions = 10 runs) sur l'entraînement. **Les mêmes 10 découpages sont réutilisés pour tous les modèles**, ce qui rend les scores appariés, une condition des tests de Friedman et Wilcoxon.
9. **Entraînement final** sur tout le jeu d'entraînement, puis **évaluation unique sur le jeu de test**.
10. **Classement et statistiques** : tri par la métrique principale sur le test, puis RPI, victoires, Friedman, Wilcoxon + Holm, et SHAP pour les meilleurs modèles.

Le déséquilibre des classes est géré par `class_weight='balanced'` pour tous les modèles qui l'acceptent, et `scale_pos_weight` pour XGBoost en binaire.

---

## Métriques et tests statistiques

| Métrique | Ce qu'elle mesure |
| --- | --- |
| Accuracy | Part de patients bien classés (trompeuse si les classes sont déséquilibrées) |
| Precision | Parmi les patients prédits « classe X », combien le sont vraiment |
| Recall | Parmi les vrais patients « classe X », combien ont été trouvés (crucial en médecine) |
| **F1** | Moyenne harmonique precision/recall : **métrique de classement par défaut** |
| ROC-AUC | Qualité du classement des probabilités, tous seuils confondus |
| AUPRC | Aire sous la courbe précision-rappel, plus informative quand les positifs sont rares |

En multiclasse : moyennes **pondérées** par la taille des classes, et ROC-AUC en one-vs-rest.

- **Test de Friedman** : « tous les modèles sont-ils équivalents ? ». Test non paramétrique sur les rangs, sur les 10 folds appariés (Demšar, 2006).
- **Wilcoxon signé par paires** : chaque modèle est comparé au meilleur sur les mêmes 10 folds.
- **Correction de Holm-Bonferroni** : avec 15 comparaisons, on s'attend à un faux positif par hasard. Holm contrôle ce risque.
- **RPI** (Relative Performance Index) : score de chaque métrique normalisé entre le pire (0) et le meilleur (1) modèle, puis moyenne sur les 6 métriques.

---

## Focus : baselines et stacking

### Baselines

Les baselines servent de **point de comparaison** : un ensemble n'a d'intérêt que s'il bat un modèle simple dans le même protocole.

| | Logistic Regression | Decision Tree |
| --- | --- | --- |
| Type | Linéaire | Règles si/alors (CART) |
| Faiblesse | **Biais** élevé (frontières linéaires seulement) | **Variance** élevée (instable) |
| Réglages | `max_iter=1000`, L2, `class_weight` | `max_depth=6`, `class_weight` |
| Grille d'optimisation | `C` ∈ {0.1, 1, 10} | `max_depth` ∈ {3, 6, 10, None}, `min_samples_split` ∈ {2, 5, 10} |

Les deux font des erreurs opposées. L'arbre est aussi la brique de base du bagging et du boosting. La standardisation est indispensable pour la régression logistique, car la régularisation L2 pénalise les coefficients.

### Stacking

Des modèles de base **différents** produisent des probabilités. Un **méta-modèle** apprend à les combiner.

Point clé, les **prédictions out-of-fold** : le méta-modèle apprend sur des prédictions faites sur des données que les modèles de base n'ont **pas vues**. Le jeu d'entraînement est découpé en 3 folds ; les modèles s'entraînent sur 2 et prédisent le 3e, en tournant. Sans cela, les modèles de base seraient trop confiants sur leurs propres données d'entraînement, et le méta-modèle sur-apprendrait (fuite de données).

| | Classical Stacking | Two-Level Stacking | Multi-Level Stacking |
| --- | --- | --- | --- |
| Implémentation | `StackingClassifier(cv=3)` | `StackingClassifier(cv=3)` | Classe `MultiLevelStackingClassifier` |
| Modèles de base | Random Forest, Extra Trees, XGBoost | Random Forest, LightGBM, AdaBoost, Logistic Regression | Random Forest, Extra Trees, GBDT, Logistic Regression |
| Méta-modèle | Logistic Regression | Gradient Boosting (non linéaire) | Niveau 1 : RF + GBDT → niveau 2 : Logistic Regression |
| Idée | Modèles forts + juge simple | Diversité maximale + juge non linéaire | Un étage de méta-modèles en plus |

Le méta-modèle reçoit les probabilités (`predict_proba`), pas les classes, car elles contiennent la confiance du modèle. Le stacking étant dans le `Pipeline`, sa procédure out-of-fold est refaite dans chaque fold de la validation croisée externe : le jeu de test n'y participe jamais.

---

## Résultats sur le jeu Dermatologie

Jeu [UCI Dermatology](https://archive.ics.uci.edu/dataset/33/dermatology) : **366 patients, 34 variables cliniques et histologiques, 6 maladies de la peau** (classe la plus rare : 20 patients, 5,5 %). Split 80/20 → 292 / 74 patients, 5 folds × 2 répétitions, graine 42, sans optimisation.

| Rang | Modèle | Famille | F1 test | F1 CV (moy. ± é.-t.) | ROC-AUC test | Temps |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Extra Trees | Bagging | 0,973 | 0,985 ± 0,012 | 0,9989 | 0,11 s |
| 2 | **Multi-Level Stacking** | Stacking | 0,973 | 0,981 ± 0,015 | 0,9985 | 2,04 s |
| 3 | **Logistic Regression** | Baseline | 0,961 | 0,976 ± 0,014 | 0,9994 | 0,01 s |
| 4 | **Two-Level Stacking** | Stacking | 0,960 | 0,974 ± 0,012 | 0,9985 | 1,08 s |
| 5 | Classical Bagging | Bagging | 0,959 | 0,969 ± 0,022 | 0,9898 | 0,10 s |
| 6 | Random Forest | Bagging | 0,959 | 0,979 ± 0,011 | 0,9983 | 0,13 s |
| 7 | **Classical Stacking** | Stacking | 0,946 | 0,974 ± 0,012 | 0,9983 | 0,73 s |
| 8 | XGBoost | Boosting | 0,946 | 0,974 ± 0,017 | 0,9954 | 0,05 s |
| 9 | **Decision Tree** | Baseline | 0,933 | 0,967 ± 0,016 | 0,9720 | 0,01 s |
| 10 | LogitBoost | Boosting | 0,932 | 0,964 ± 0,017 | 0,9976 | 0,32 s |
| 11 | Random Subspace | Bagging | 0,919 | 0,967 ± 0,016 | 0,9978 | 0,13 s |
| 12 | CatBoost (repli HistGB) | Boosting | 0,919 | 0,962 ± 0,020 | 0,9948 | 0,29 s |
| 13 | LightGBM | Boosting | 0,916 | 0,967 ± 0,016 | 0,9968 | 0,07 s |
| 14 | Dagging | Bagging | 0,902 | 0,960 ± 0,020 | 0,9956 | 0,01 s |
| 15 | Classical Boosting | Boosting | 0,899 | 0,958 ± 0,021 | 0,9959 | 0,46 s |
| 16 | AdaBoost | Boosting | 0,853 | 0,852 ± 0,147 | 0,9916 | 0,16 s |

**Statistiques** : Friedman χ² = 52,45, p < 0,0001, donc les modèles ne sont pas tous équivalents. Mais après correction de Holm, **seul AdaBoost est significativement moins bon** que le meilleur modèle : le haut du classement est une égalité statistique.

**Interprétation :**

- Avec 74 patients de test, **une erreur ≈ 0,013 de F1**. Multi-Level Stacking et Extra Trees font 2 erreurs, Logistic Regression 3.
- **La régression logistique, 3e sur 16**, montre que les données sont presque linéairement séparables : les ensembles ont peu de marge.
- **La diversité aide le stacking** : Classical (3 modèles à base d'arbres) 0,946 → Two-Level (familles mélangées) 0,960 → Multi-Level 0,973.
- **Le stacking ne gagne pas nettement** car les modèles de base, déjà à 97–98 %, se trompent sur les mêmes patients difficiles : les erreurs sont corrélées, le méta-modèle n'a rien à corriger.
- **Coût** : le stacking est 80 à 230 fois plus lent que la régression logistique. Sur ce jeu, la régression logistique ou Extra Trees sont le meilleur compromis.
- **Reproductible** : avec la graine 42, les mêmes scores ont été obtenus sur deux machines différentes (Linux et Windows).

---

## Architecture du projet

```text
EnsembleLab/
├── app.py                     # Serveur web Tornado + API REST
├── requirements.txt           # Dépendances Python
├── run.bat                    # Lancement Windows (Python classique)
├── run_anaconda.bat           # Lancement Windows (Anaconda, crée l'environnement au 1er lancement)
├── backend/
│   ├── config.py              # Configuration du protocole, catalogue des 16 modèles, 6 métriques
│   ├── storage.py             # Persistance locale JSON + joblib (datasets, expériences, modèles)
│   ├── data_engine.py         # Lecture des fichiers (.csv/.tsv/.data/.arff/.zip) et audit qualité
│   ├── ml_engine.py           # Pipelines, 16 modèles, validation croisée, optimisation, évaluation
│   ├── stats_engine.py        # Friedman, Wilcoxon + Holm, RPI, victoires
│   └── explain_engine.py      # Importance des variables, SHAP, prédicteur patient
├── frontend/
│   ├── index.html             # Application monopage
│   ├── css/styles.css         # Styles + feuille d'impression A4
│   └── js/
│       ├── api.js             # Client de l'API REST, exports SVG/PNG
│       ├── charts.js          # Graphiques SVG (barres, ROC/PR, SHAP…)
│       ├── views_dashboard.js # Overview, Datasets, import, Settings
│       ├── views_training.js  # Model Training, Model Comparison + statistiques
│       ├── views_analytics.js # Performance Analytics, Explainability, prédicteur patient
│       ├── views_history.js   # Historique et rapport A4
│       └── app.js             # Routage et suivi de l'entraînement en direct
└── workspace_data/
    └── datasets/              # Jeu Dermatologie fourni (+ ceux que vous importez)
```

Les dossiers `workspace_data/experiments/` et `workspace_data/models/` sont créés automatiquement à la première expérience. Ils ne sont pas versionnés.

### Où trouver quoi dans le code

| Élément | Emplacement |
| --- | --- |
| Construction des 16 modèles et grilles d'hyperparamètres | `build_estimator()`, `backend/ml_engine.py` |
| Stacking à 3 niveaux | `MultiLevelStackingClassifier`, `backend/ml_engine.py` |
| Protocole complet | `run_benchmark_experiment()`, `backend/ml_engine.py` |
| Calcul des 6 métriques | `_compute_six_metrics()`, `backend/ml_engine.py` |
| Tests statistiques | `compute_statistical_comparison()`, `backend/stats_engine.py` |
| SHAP et prédicteur patient | `compute_shap_matrix()`, `predict_patient_with_explanation()`, `backend/explain_engine.py` |

### API REST

| Méthode | Route | Rôle |
| --- | --- | --- |
| GET | `/api/bootstrap` | État initial de l'application |
| GET / PUT | `/api/settings` | Lire / modifier les réglages |
| POST | `/api/datasets/preview` | Prévisualiser un fichier avant import |
| POST | `/api/datasets/upload` | Importer un dataset |
| GET / PUT / DELETE | `/api/datasets/{id}` | Détail / modification / suppression d'un dataset |
| POST | `/api/experiments/run` | Lancer une expérience (en arrière-plan) |
| GET / DELETE | `/api/experiments/{id}` | Résultats / suppression d'une expérience |
| GET | `/api/experiments/{id}/export?format=csv\|json` | Export des résultats |
| GET | `/api/experiments/{id}/shap/{model_id}` | Résumé SHAP d'un modèle |
| POST | `/api/experiments/{id}/predict` | Prédiction et explication pour un patient |

---

## Limites connues

- Les tests de Wilcoxon et Friedman sur des folds répétés supposent des folds indépendants, alors que leurs jeux d'entraînement se recouvrent : les p-values sont un peu optimistes (alternative : test t corrigé de Nadeau–Bengio).
- Le « meilleur modèle » est choisi sur le jeu de test, donc son score est légèrement optimiste. Les tests statistiques, eux, utilisent la validation croisée.
- `class_weight` n'est pas appliqué partout (AdaBoost, modèles Gradient Boosting, XGBoost en multiclasse).
- L'optimisation du stacking ne porte que sur le méta-modèle (ou `cv`) ; les modèles de base gardent des réglages fixes.
- Le SHAP des modèles de stacking est une approximation (interventionnelle, ajustée pour respecter l'additivité). Le TreeSHAP exact n'est utilisé que pour XGBoost et LightGBM.
- Un seul jeu de données et une seule graine : le classement des premiers modèles peut changer avec une autre graine.
- En binaire, la classe « positive » est celle d'indice 1 après encodage alphabétique : à vérifier selon le dataset.
- Un modèle sauvegardé (`.joblib`) peut ne pas se recharger avec une autre version de scikit-learn. En cas de souci, relancer l'expérience.

---

## Équipe

**Abdou Touiti · Ibrahim Zerzeri · Souleima Rebai · Med Habibi · Adem ben Chiboub · Rayen El Ayech**

Projet réalisé dans le cadre du module *Advanced Machine Learning*.
