# ── STEP 1: Import Libraries ──
import numpy as np  # Load compressed PCA matrices
import pandas as pd  # Format comparison metrics table
import matplotlib.pyplot as plt  # Plot side-by-side confusion matrices
from sklearn.linear_model import LogisticRegression  # Cost-sensitive linear baseline
from sklearn.ensemble import RandomForestClassifier  # Cost-sensitive tree ensemble
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

# ── STEP 2: Load Leak-Free PCA Datasets ──
data = np.load("data/pca_processed.npz")  # Load 19-component PCA data
X_train_pca = data["X_train_pca"]  # 395,216 training flows
X_test_pca = data["X_test_pca"]  # 98,805 unseen test flows
y_train = data["y_train"]  # Training labels (0 = Benign, 1 = Anomaly)
y_test = data["y_test"]  # Testing labels

# ── STEP 3: Train Cost-Sensitive Models (Balanced Class Weights) ──
models = {
    "Balanced Logistic Regression": LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=42
    ),
    "Balanced Random Forest": RandomForestClassifier(
        n_estimators=50, class_weight="balanced", n_jobs=-1, random_state=42
    ),
}

results = []
cms = {}

for name, clf in models.items():
    print(f"Training {name} on {X_train_pca.shape[0]:,} flows...")
    clf.fit(X_train_pca, y_train)  # Fit model on 19 PCA components
    y_pred = clf.predict(X_test_pca)  # Predict classes on 98,805 test flows
    y_prob = clf.predict_proba(X_test_pca)[:, 1]  # Predict anomaly probability

    cm = confusion_matrix(y_test, y_pred)
    cms[name] = cm
    benign_recall = cm[0, 0] / (cm[0, 0] + cm[0, 1])  # Specificity (Normal traffic kept open)

    results.append({
        "Model": name,
        "Accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
        "Benign_Recall": round(benign_recall * 100, 2),
        "Anomaly_Precision": round(precision_score(y_test, y_pred) * 100, 2),
        "Anomaly_Recall": round(recall_score(y_test, y_pred) * 100, 2),
        "F1_Score": round(f1_score(y_test, y_pred) * 100, 2),
        "ROC_AUC": round(roc_auc_score(y_test, y_prob), 4),
    })

# ── STEP 4: Print Benchmark Table & Export Confusion Matrices ──
summary_df = pd.DataFrame(results)
print("\n=== PCA NETWORK ANOMALY DETECTION BENCHMARK (98,805 UNSEEN FLOWS) ===")
print(summary_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (name, cm) in zip(axes, cms.items()):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Benign (0)", "Anomaly (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format=",")
    ax.set_title(name)

plt.suptitle("Confusion Matrices on 19-Component PCA Test Set (n = 98,805)")
plt.tight_layout()
plt.savefig("results/step3_confusion_matrices.png", dpi=150)  # Save thesis figure
print("\nSaved thesis chart successfully: results/step3_confusion_matrices.png")