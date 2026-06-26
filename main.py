import joblib
import numpy as np
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

# Enforce strict deterministic reproducibility framework
np.random.seed(42)

# =====================================================================
# CONFIGURATION MANAGEMENT LAYER (Production Anti-Hardcoding Pattern)
# =====================================================================
CONFIG = {
    "DATASET_ID": 45,  # Mandated Heart Disease repository index
    "MODEL_OUTPUT_PATH": "production_disease_prediction_pipeline.pkl",
    "CATEGORICAL_FEATURES": ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal'],
    "PARAM_GRID": {
        'classifier__n_estimators': [100, 200],
        'classifier__max_depth': [4, 6],
        'classifier__min_samples_leaf': [2, 4]
    }
}

# =====================================================================
# PHASE 1: COMPLIANT DATA INGESTION (REAL UCI MEDICAL REPOSITORY)
# =====================================================================
print("--- Step 1: Fetching Authentic UCI Heart Disease Dataset Live ---")
heart_disease = fetch_ucirepo(id=CONFIG["DATASET_ID"])

X_raw = heart_disease.data.features.copy()
y_raw = heart_disease.data.targets.copy()

# Map multi-class clinical targets into a strict binary format: 0 = Healthy, 1 = Disease Present
y_mapped = (y_raw > 0).astype(int).values.ravel()

# Isolate numeric continuous features dynamically from categorical flags
numeric_features = [col for col in X_raw.columns if col not in CONFIG["CATEGORICAL_FEATURES"]]

# Stratified split to protect diagnostic clinical balance limits
X_train, X_test, y_train, y_test = train_test_split(
    X_raw, y_mapped, test_size=0.2, random_state=42, stratify=y_mapped
)

# =====================================================================
# PHASE 2: ATOMIC COMPOSITE PREPROCESSING PIPELINE
# =====================================================================
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, CONFIG["CATEGORICAL_FEATURES"])
    ]
)

medical_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42, class_weight='balanced'))
])

# =====================================================================
# PHASE 3: GRID SEARCH CROSS-VALIDATION
# =====================================================================
print("Executing Stratified Cross-Validated Optimization for Clinical Disease Engine...")
grid_search = GridSearchCV(medical_pipeline, CONFIG["PARAM_GRID"], cv=5, scoring='f1', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_medical_model = grid_search.best_estimator_
print(f"Optimal Parameters Discovered: {grid_search.best_params_}")

# =====================================================================
# PHASE 4: AUDITOR EVALUATION METRICS
# =====================================================================
y_predicted = best_medical_model.predict(X_test)
y_prob = best_medical_model.predict_proba(X_test)[:, 1]

print("\n" + "=" * 60)
print("          PRODUCTION CLINICAL DISEASE PREDICTION REPORT        ")
print("=" * 60)
print("\n[1] Diagnostic Evaluation (Target 1 = Disease Present):")
print(classification_report(y_test, y_predicted, target_names=['Healthy Group', 'Heart Disease Cohort']))

print("[2] Diagnostic Confusion Matrix:")
print(confusion_matrix(y_test, y_predicted))

print(f"\n[3] Receiver Operating Characteristic (ROC-AUC) Score: {roc_auc_score(y_test, y_prob):.4f}")
print("=" * 60)

# =====================================================================
# PHASE 5: PRODUCTION SERIALIZATION
# =====================================================================
print(f"\n--- Serializing Complete Medical Pipeline Object to '{CONFIG['MODEL_OUTPUT_PATH']}' ---")
joblib.dump(best_medical_model, CONFIG["MODEL_OUTPUT_PATH"])
print("Success! Certified production disease prediction pipeline asset exported successfully.")