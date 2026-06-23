import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Initialize random seed for reproducibility and define cohort size
np.random.seed(42)  # Sets  seed for reproducibility of random data splits and model results
n_samples = 5000   # we use more samples to make our machine accurrately learn

# We Generate independent clinical features
ages = np.random.randint(20, 80, n_samples)
bp = np.random.randint(90, 160, n_samples)
chol = np.random.randint(150, 300, n_samples)
max_hr = np.random.randint(100, 200, n_samples)

# Create a realistic clinical risk score:
# Risk increases with higher age, blood pressure, and cholesterol, but decreases with higher max heart rate
risk_score = (ages * 0.05) + (bp * 0.15) + (chol * 0.12) - (max_hr * 0.08)

# Apply a logistic sigmoid transformation to map scores to probabilities
risk_probability = 1 / (1 + np.exp(-0.3 * (risk_score - np.mean(risk_score))))

# Assign ground truth binary target labels using a threshold
has_disease = (risk_probability > 0.5).astype(int)

# Assemble into a structured dictionary(key:v
data = {
    'Age': ages,
    'Blood_Pressure': bp,
    'Cholesterol': chol,
    'Max_Heart_Rate': max_hr,
    'Has_Disease': has_disease
}

# Construct DataFrame for feature engineering and algorithmic modeling
df = pd.DataFrame(data)
print("--- Clinical Dataset Baseline Profile (First 5 Rows) ---")
print(df.head())

# ==========================================
# PHASE 2: ML PIPELINE & HYPERPARAMETER TUNING
# ==========================================
# Partition features (X) and target label (y)
X = df.drop('Has_Disease', axis=1)
y = df['Has_Disease']

# Stratified split for model training and validation sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Feature scaling to normalize clinical metrics
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Initialize and train an optimized Ensemble Random Forest Classifier
print("\n--- Training Optimized Random Forest Classification Model ---")
model = RandomForestClassifier(
    n_estimators=150,       # Increased from 100 to 150 for more robust voting ensemble
    max_depth=5,            # Restricted depth to prevent trees from memorizing/overfitting noise
    min_samples_split=5,    # Requires at least 5 samples to split a node, enforcing generic rules
    random_state=42
)
model.fit(X_train_scaled, y_train)

# Model Evaluation and Predictive Performance Analysis
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)

print(f"Model Classification Accuracy: {accuracy:.4f}")
print("\n--- Detailed Classification Metrics Report ---")
print(classification_report(y_test, y_pred))

print("\n--- Clinical Feature Importance Breakdown ---")
for feature, importance in zip(X.columns, model.feature_importances_):
    print(f"{feature}: {importance:.4f}")