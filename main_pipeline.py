import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# ── STEP 1: Pipeline Initialization ──
print("[*] Initializing Statistical Network Anomaly Detection Pipeline...")
print("[*] Architecture: Z-score Normalization -> PCA (95% Variance) -> Logistic Regression")

# ── STEP 2: Baseline Synthetic Flow Generator ──
# CIC-IDS2017 high-dimensional flow structure simulation
np.random.seed(42)
n_samples = 3000
n_features = 40  # Simulating network traffic flow metrics

X_synthetic = np.random.randn(n_samples, n_features)
# Class distribution: 85% Benign (0), 15% Malicious Anomaly (1)
y_synthetic = np.random.choice([0, 1], size=n_samples, p=[0.85, 0.15])

# ── STEP 3: Standardization (Zero Mean, Unit Variance) ──
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_synthetic)

# ── STEP 4: PCA Dimensionality Reduction ──
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(X_scaled)
print(f"[+] Original Features: {n_features} -> Extracted Principal Components: {X_pca.shape[1]}")
print(f"[+] Total Explained Variance Ratio: {np.sum(pca.explained_variance_ratio_):.4f}")

# ── STEP 5: Train/Test Split (Stratified) ──
X_train, X_test, y_train, y_test = train_test_split(
    X_pca, y_synthetic, test_size=0.25, random_state=42, stratify=y_synthetic
)

# ── STEP 6: Logistic Regression Classification ──
classifier = LogisticRegression(solver='lbfgs', max_iter=1000, class_weight='balanced')
classifier.fit(X_train, y_train)

# ── STEP 7: Evaluation Metrics ──
y_pred = classifier.predict(X_test)

print("\n" + "=" * 50)
print("            CONFUSION MATRIX")
print("=" * 50)
print(confusion_matrix(y_test, y_pred))

print("\n" + "=" * 50)
print("       STATISTICAL CLASSIFICATION REPORT")
print("=" * 50)
print(classification_report(y_test, y_pred, target_names=["Benign (0)", "Anomaly (1)"]))