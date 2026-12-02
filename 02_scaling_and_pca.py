# ── STEP 1: Import Libraries ──
import numpy as np  # Save processed arrays and compute variance sums
import pandas as pd  # Load audited network dataset
import matplotlib.pyplot as plt  # Plot PCA Scree & Cumulative Variance chart
from sklearn.model_selection import train_test_split  # Split data before preprocessing
from sklearn.preprocessing import StandardScaler  # Z-score standardization (mean=0, std=1)
from sklearn.decomposition import PCA  # Principal Component Analysis (95% variance)

# ── STEP 2: Load Real Network Dataset & Split First (No Data Leakage) ──
df = pd.read_csv("data/network_traffic.csv")  # Load 494,021 connections
X = df.drop(columns=["is_attack"])  # 38 network traffic features
y = df["is_attack"]  # Target label (0 = Benign, 1 = Anomaly)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ── STEP 3: Fit Z-Score Standardization on Train Set Only ──
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # Learn mean & std from train set only
X_test_scaled = scaler.transform(X_test)  # Apply train parameters to unseen test set

# ── STEP 4: Fit PCA (95% Variance) on Scaled Train Set ──
pca = PCA(n_components=0.95, random_state=42)
X_train_pca = pca.fit_transform(X_train_scaled)  # Extract principal components
X_test_pca = pca.transform(X_test_scaled)  # Project test set into same PCA space

cum_variance = np.cumsum(pca.explained_variance_ratio_) * 100

print("=== Z-SCORE SCALING & PCA DIMENSIONALITY REDUCTION ===")
print(f"Training Samples          : {X_train.shape[0]:,} (80%)")
print(f"Testing Samples           : {X_test.shape[0]:,} (20%)")
print(f"Original Features         : {X_train.shape[1]}")
print(f"PCA Components (95% Var)  : {X_train_pca.shape[1]}")
print(f"Features Compressed       : {X_train.shape[1] - X_train_pca.shape[1]} redundant columns removed")
print(f"Exact Variance Retained   : {cum_variance[-1]:.2f}%")

# ── STEP 5: Export Scree Plot & Save Processed Data ──
components = np.arange(1, len(cum_variance) + 1)
indiv_variance = pca.explained_variance_ratio_ * 100

plt.figure(figsize=(9, 5))
plt.bar(components, indiv_variance, alpha=0.6, color="#2b8cbe", label="Individual Variance (%)")
plt.plot(components, cum_variance, marker="o", color="#b91c1c", linewidth=2, label="Cumulative Variance (%)")
plt.axhline(y=95, color="#2ca25f", linestyle="--", linewidth=1.5, label="95% Variance Threshold")
plt.title("PCA Explained Variance Across Principal Components (Train Set)")
plt.xlabel("Principal Component Index (PC1, PC2, ...)")
plt.ylabel("Explained Variance (%)")
plt.xticks(components)
plt.ylim(0, 105)
plt.legend(loc="center right")
plt.tight_layout()
plt.savefig("results/step2_pca_variance.png", dpi=150)  # Export thesis chart

np.savez_compressed(
    "data/pca_processed.npz",
    X_train_pca=X_train_pca,
    X_test_pca=X_test_pca,
    y_train=y_train.to_numpy(),
    y_test=y_test.to_numpy()
)
print("\nSaved thesis chart   : results/step2_pca_variance.png")
print("Saved PCA matrices   : data/pca_processed.npz")