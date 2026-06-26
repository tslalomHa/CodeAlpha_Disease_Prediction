# CodeAlpha Task 4: Disease Prediction from Medical Data

##  Project Overview
This repository contains an end-to-end, clinically isolated Machine Learning pipeline designed to predict the probability of heart disease based on patient clinical profiles. Utilizing the authentic Cleveland Heart Disease dataset fetched directly from the UCI Machine Learning Repository, this implementation is built to satisfy strict production data hygiene standards, preventing data leakage and handling real-world missing data profiles automatically.

The final optimized ensemble classifier provides highly calibrated diagnostic risk metrics, ensuring balanced precision and recall necessary for clinical decision-support systems.

---

##  Production Architecture & Engineering Features

### 1. Direct UCI Repository Integration
Instead of relying on modified local CSV files or synthetic approximations, this architecture features native API data ingestion using `ucimlrepo` to source live, uncorrupted clinical variables from the **UCI Heart Disease Dataset (ID: 45)**. Multi-class targets are converted into a clear binary target profile:
* **0**: Healthy / No Disease Present
* **1**: Ischemic Heart Disease Present

### 2. Leakage-Proof Composite Transformers
To ensure clinical validation metrics are untainted, feature transformations are isolated into a modular `ColumnTransformer` execution block:
* **Continuous Features**: Imputed using the median tracking vector (`SimpleImputer`) and scaled via `RobustScaler` to limit the skewing impact of extreme biometric outliers.
* **Categorical Clinical Features**: Imputed using frequentist modes and encoded using a sparse-disabled `OneHotEncoder` to handle potential unseen dummy variables during deployment.

### 3. Hyperparameter Tuning & Ensemble Optimization
* **Algorithm**: Random Forest Classifier configured with a `class_weight='balanced'` argument to manage minor diagnostic target skews.
* **Optimization Engine**: 5-Fold Stratified Cross-Validated Grid Search (`GridSearchCV`) explicitly maximizing the $F_1$-score rather than naive accuracy.
* **Search Space Space**: Controls tree population growth (`n_estimators`), model complexity boundaries (`max_depth`), and leaf node size limits (`min_samples_leaf`) to guarantee generalization.

---

##  Evaluation Metrics & Validation Logs

The pipeline outputs an exhaustive evaluation suite on the unlearned testing fold, matching all requested diagnostic markers:

| Evaluation Metric | Pipeline Performance |
| :--- | :--- |
| **Receiver Operating Characteristic (ROC-AUC)** | **0.9513** |
| **Heart Disease Cohort F1-Score** | **0.89** |
| **Heart Disease Cohort Recall (Sensitivity)**| **0.89** |
| **Healthy Group Precision** | **0.91** |

### Diagnostic Confusion Matrix
* **True Negatives (Correctly identified healthy patients)**: 30
* **False Positives (Healthy patients flagged at risk)**: 3
* **False Negatives (Missed cardiac instances)**: 3
* **True Positives (Correctly flagged heart disease)**: 25

---

##  Repository Structure
```text
CodeAlpha_Disease_Prediction/
│
├── main.py                                    # Live data fetching, pipeline compilation, and metric auditing
├── production_disease_prediction_pipeline.pkl # Saved joblib production pipeline object
├── README.md                                  # System architecture and documentation
└── .gitignore                                 # Cache and system file exclusion rules