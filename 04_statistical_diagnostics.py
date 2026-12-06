# ── STEP 1: Import Libraries & Load Data ──
import time  # Measure training speed difference with and without PCA
import numpy as np  # Compute inverse correlation matrix for VIF and confidence intervals
import pandas as pd  # Format statistical tables for VIF, Loadings, and CV results
import matplotlib.pyplot as plt  # Export PCA Factor Loadings visual chart
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate  # Leak-free validation
from sklearn.preprocessing import StandardScaler  # Z-score standardization
from sklearn.decomposition import PCA  # Principal Component Analysis (95% variance)
from sklearn.linear_model import LogisticRegression  # Cost-sensitive linear classifier
from sklearn.pipeline import Pipeline  # Bundle scaling, PCA, and model safely inside CV folds

df = pd.read_csv("data/network_traffic.csv")  # Load 494,021 network flows
X = df.drop(columns=["is_attack"])  # 38 network traffic features
y = df["is_attack"]  # Target label (0 = Benign, 1 = Anomaly)

X_train, _, y_train, _ = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# ── STEP 2: Multicollinearity Audit via VIF (Train Set Only) ──
corr_matrix = np.corrcoef(X_train.to_numpy(), rowvar=False)  # 38x38 feature correlation matrix
corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)  # Replace NaN from constant columns with 0
inv_corr = np.linalg.pinv(corr_matrix)  # Pseudo-inverse of correlation matrix
vif_values = np.diag(inv_corr)  # Diagonal elements equal exact Variance Inflation Factors

vif_df = pd.DataFrame({
    "Feature": X.columns,
    "VIF": np.round(vif_values, 2)
}).sort_values(by="VIF", ascending=False)

severe_vif_count = (vif_df["VIF"] > 10).sum()

print("=== 1. MULTICOLLINEARITY DIAGNOSTIC (VARIANCE INFLATION FACTOR) ===")
print(f"Total Original Features        : {X.shape[1]}")
print(f"Features with Severe VIF (>10) : {severe_vif_count} / {X.shape[1]}")
print("Top 5 Most Collinear Features:")
print(vif_df.head(5).to_string(index=False))

# ── STEP 3: PCA Factor Loadings Interpretation (PC1 & PC2) ──
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)  # Standardize training features only
pca = PCA(n_components=0.95, random_state=42)
pca.fit(X_train_scaled)  # Fit PCA retaining 95% cumulative variance

# Compute statistical factor loadings: L = Eigenvectors * sqrt(Eigenvalues)
loadings = pca.components_.T * np.sqrt(pca.explained_variance_)
loadings_df = pd.DataFrame(
    loadings[:, :2],
    index=X.columns,
    columns=["PC1_Loading", "PC2_Loading"]
)

print("\n=== 2. PCA FACTOR LOADINGS (INTERPRETING PC1 & PC2) ===")
print(f"PC1 Explained Variance : {pca.explained_variance_ratio_[0] * 100:.2f}%")
print("Top 5 Features Driving PC1:")
top_pc1 = loadings_df.reindex(loadings_df["PC1_Loading"].abs().sort_values(ascending=False).index).head(5)
print(top_pc1[["PC1_Loading"]].round(3).to_string())

print(f"\nPC2 Explained Variance : {pca.explained_variance_ratio_[1] * 100:.2f}%")
print("Top 5 Features Driving PC2:")
top_pc2 = loadings_df.reindex(loadings_df["PC2_Loading"].abs().sort_values(ascending=False).index).head(5)
print(top_pc2[["PC2_Loading"]].round(3).to_string())

# Plot Top 8 Feature Loadings for PC1 and PC2
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for idx, (col, title, color) in enumerate([
    ("PC1_Loading", f"PC1 Top Loadings ({pca.explained_variance_ratio_[0]*100:.1f}% Var)", "#2b8cbe"),
    ("PC2_Loading", f"PC2 Top Loadings ({pca.explained_variance_ratio_[1]*100:.1f}% Var)", "#8856a7")
]):
    subset = loadings_df.reindex(loadings_df[col].abs().sort_values(ascending=False).index).head(8).iloc[::-1]
    axes[idx].barh(subset.index, subset[col], color=color, alpha=0.85)
    axes[idx].axvline(0, color="black", linewidth=0.8)
    axes[idx].set_title(title)
    axes[idx].set_xlabel("Factor Loading Correlation (-1 to +1)")
    axes[idx].set_xlim(-1.0, 1.0)

plt.suptitle("PCA Statistical Factor Loadings on Network Traffic Features")
plt.tight_layout()
plt.savefig("results/step4_pca_loadings.png", dpi=150)  # Export thesis loadings figure

# ── STEP 4: Ablation Study & 5-Fold Stratified Cross-Validation (95% CI) ──
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)  # 5-fold stratified splits

pipelines = {
    "Without PCA (All 38 Features)": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))
    ]),
    "With PCA (19 Components, 95% Var)": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95, random_state=42)),
        ("clf", LogisticRegression(max_iter=500, class_weight="balanced", random_state=42))
    ])
}

ablation_rows = []
print("\n=== 3. ABLATION STUDY & 5-FOLD CROSS-VALIDATION (494,021 FLOWS) ===")

for name, pipe in pipelines.items():
    start_time = time.time()
    scores = cross_validate(
        pipe, X, y, cv=cv, scoring=["accuracy", "f1", "roc_auc"], n_jobs=-1
    )
    elapsed = time.time() - start_time

    acc_mean = scores["test_accuracy"].mean() * 100
    acc_se = scores["test_accuracy"].std(ddof=1) / np.sqrt(5) * 100
    acc_ci = 1.96 * acc_se  # 95% Confidence Interval half-width

    f1_mean = scores["test_f1"].mean() * 100
    auc_mean = scores["test_roc_auc"].mean()

    ablation_rows.append({
        "Pipeline": name,
        "Mean_Accuracy": f"{acc_mean:.2f}% (+/- {acc_ci:.2f}%)",
        "Mean_F1": f"{f1_mean:.2f}%",
        "Mean_ROC_AUC": f"{auc_mean:.4f}",
        "CV_Runtime_Sec": round(elapsed, 2)
    })

ablation_df = pd.DataFrame(ablation_rows)
print(ablation_df.to_string(index=False))
print("\nSaved thesis chart successfully: results/step4_pca_loadings.png")