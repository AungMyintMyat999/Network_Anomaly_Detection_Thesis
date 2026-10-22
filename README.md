# Network Anomaly Detection System (Thesis Research)

A statistical machine learning pipeline for detecting network anomalies and malicious intrusions, utilizing Dimensionality Reduction (PCA) and Cost-Sensitive Classification (Logistic Regression).

---

## 📌 Project Architecture & Methodology

1. **Standardization (Z-score Normalization):**
   Scales all high-dimensional network flow metrics to zero mean and unit variance ($Z = \frac{X - \mu}{\sigma}$) to prevent feature dominance during covariance computation.
2. **Dimensionality Reduction (PCA):**
   Applies Principal Component Analysis (PCA) to retain 95% of cumulative explained variance, effectively compressing redundant features and mitigating multicollinearity.
3. **Cost-Sensitive Classification (Logistic Regression):**
   Estimates posterior probabilities of flow classification using an inverse-frequency balanced loss function (`class_weight='balanced'`).

---

## 📊 Milestone Progression & Commit History

### Commit 1: Initial Baseline (`Initial commit: Network Anomaly Pipeline`)
* **Objective:** Establish the end-to-end data processing, normalization, and evaluation pipeline.
* **Findings:** The model suffered severely from the **Class Imbalance Problem** (85% Benign vs 15% Anomaly).
* **Baseline Result:**
  * **Accuracy:** 85% (Accuracy Paradox)
  * **Anomaly Recall:** 0% (Failed to capture any positive anomalies; True Positives = 0)

### Commit 2: Class Imbalance Remediation (`Fix class imbalance: Apply balanced class weights`)
* **Objective:** Introduce inverse class-frequency penalty weights to force the loss function to penalize missed positive anomalies.
* **Resulting Shift:**
  * **Anomaly Recall:** Increased from 0% to **49%** (55 out of 112 anomalies caught).
  * **Detection Matrix:** Shifted the decision boundary from majority-class blindness to active anomaly detection.

---

## 📁 Repository File Structure

* `main_pipeline.py` - Core statistical pipeline containing data loading, standard scaling, PCA projection, and weighted model evaluation.
* `.gitignore` - Production exclusion rules preventing local environments (`.venv`), temporary caches, and large CSV datasets from being committed.
* `README.md` - Formal research summary, pipeline architecture documentation, and experimental tracking.
* `data/` *(Local only)* - Dedicated local directory configured to store authentic CIC-IDS2017 benchmark CSV datasets.

---

## 👤 Author
* **Name:** Aung Myint Myat
* **Field:** Statistics & Computer Science