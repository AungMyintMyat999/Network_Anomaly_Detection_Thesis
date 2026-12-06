# Network Anomaly Detection System (Thesis Research)

A leak-free statistical machine learning pipeline for detecting network anomalies and malicious intrusions on real benchmark traffic data (`494,021` connections), utilizing **Z-score Standardization**, **Principal Component Analysis (PCA)**, **Multicollinearity Diagnostics (VIF)**, and **Cost-Sensitive Classification**.

---

## 📌 Project Architecture & Methodology
1. **Leak-Free Train/Test Partitioning:** Splits network traffic into `80%` training (`395,216` flows) and `20%` unseen testing (`98,805` flows) *before* fitting any transformers to prevent data leakage.
2. **Multicollinearity Audit (VIF):** Quantifies severe feature redundancy across all `38` continuous metrics using the inverse correlation matrix ($R^{-1}_{jj}$) prior to dimensionality reduction.
3. **Standardization & PCA:** Scales training features to zero mean and unit variance ($Z = \frac{X - \mu}{\sigma}$) and retains `95.17%` of cumulative explained variance using only **`19` Principal Components** (`50%` compression).
4. **Cost-Sensitive Classification & 5-Fold CV:** Applies inverse-frequency class weights (`class_weight='balanced'`) and evaluates model stability across 5 stratified folds with 95% confidence intervals.

---

## 📁 Repository File Structure
* `01_network_data_audit.py` — Fetches the benchmark network intrusion dataset (`494,021` flows), constructs binary labels (`0 = Benign`, `1 = Anomaly`), audits class balance, and exports `data/network_traffic.csv`.
* `02_scaling_and_pca.py` — Performs stratified 80/20 splitting, fits Z-score scaling and PCA (`95%` variance) strictly on training data, and exports `results/step2_pca_variance.png`.
* `03_anomaly_classification.py` — Trains and benchmarks Balanced Logistic Regression against Balanced Random Forest on the 19 PCA components and exports `results/step3_confusion_matrices.png`.
* `04_statistical_diagnostics.py` — Computes VIF multicollinearity diagnostics, extracts PCA factor loadings (`PC1` & `PC2`), runs a 5-fold cross-validated ablation study, and exports `results/step4_pca_loadings.png`.
* `aegisstat_demo.html` — Interactive browser-based visual workbench demonstrating 2D PCA subspace projection, Sigmoid log-odds, and threshold tradeoff dynamics.
* `results/` — High-resolution thesis figures (scree plot, confusion matrices, and PCA factor loadings).

---

## 📊 Experimental & Statistical Results

### 1. Multicollinearity Audit & PCA Dimensionality Reduction
* **Severe Collinearity Detected:** `16` out of `38` original features exhibited $\text{VIF} > 10$ (peaking at `srv_serror_rate` = `1197.87` and `dst_host_srv_serror_rate` = `1042.12`).
* **PCA Compression:** Reduced `38` correlated features into **`19` orthogonal Principal Components** while preserving **`95.17%`** of cumulative variance.
* **Latent Component Interpretation:** `PC1` (`22.29%` variance) contrasts single-service flow consistency against TCP SYN errors, while `PC2` (`12.54%` variance) isolates `REJ` connection-rejection scanning patterns.

![PCA Explained Variance](results/step2_pca_variance.png)
![PCA Factor Loadings](results/step4_pca_loadings.png)

### 2. Cost-Sensitive Holdout Benchmark (98,805 Unseen Flows)
| Model | Accuracy | Benign Recall (Specificity) | Anomaly Precision | Anomaly Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Balanced Logistic Regression** | `98.97%` | `99.74%` | `99.94%` | `98.78%` | `99.35%` | `0.9966` |
| **Balanced Random Forest** | **`99.94%`** | **`99.92%`** | **`99.98%`** | **`99.95%`** | **`99.96%`** | **`0.9999`** |

![Confusion Matrices](results/step3_confusion_matrices.png)

### 3. Ablation Study & 5-Fold Stratified Cross-Validation (494,021 Flows)
| Pipeline Configuration | Mean Accuracy (95% CI) | Mean F1-Score | Mean ROC-AUC | 5-Fold Runtime |
| :--- | :---: | :---: | :---: | :---: |
| **Without PCA (All 38 Features)** | `99.37% (+/- 0.04%)` | `99.60%` | `0.9994` | `14.82 sec` |
| **With PCA (19 Components, 95% Var)** | `98.98% (+/- 0.02%)` | `99.36%` | `0.9964` | **`8.26 sec`** |

---

## 🚀 How to Run
```bash
git clone [https://github.com/AungMyintMyat999/Network_Anomaly_Detection_Thesis.git](https://github.com/AungMyintMyat999/Network_Anomaly_Detection_Thesis.git)
cd Network_Anomaly_Detection_Thesis
pip install pandas numpy matplotlib scikit-learn

python 01_network_data_audit.py
python 02_scaling_and_pca.py
python 03_anomaly_classification.py
python 04_statistical_diagnostics.py
```

---

## 👤 Author
* **Name:** Aung Myint Myat (Edward)
* **Field:** Department of Statistics & Computer Science, Sivas Cumhuriyet Üniversitesi
