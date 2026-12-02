# Network Anomaly Detection System (Thesis Research)

A leak-free statistical machine learning pipeline for detecting network anomalies and malicious intrusions on real benchmark traffic data (`494,021` connections), utilizing **Z-score Standardization**, **Principal Component Analysis (PCA)**, and **Cost-Sensitive Classification**.

---

## 📌 Project Architecture & Methodology
1. **Leak-Free Train/Test Partitioning:** Splits network traffic into `80%` training (`395,216` flows) and `20%` unseen testing (`98,805` flows) *before* fitting any transformers to prevent data leakage.
2. **Standardization (Z-score Normalization):** Scales all `38` continuous network flow metrics to zero mean and unit variance ($Z = \frac{X - \mu}{\sigma}$) using training-set statistics only.
3. **Dimensionality Reduction (PCA):** Retains `95.17%` of cumulative explained variance using only **`19` Principal Components**, compressing `50%` of redundant features and eliminating multicollinearity.
4. **Cost-Sensitive Classification:** Applies inverse-frequency class weights (`class_weight='balanced'`) to handle severe class imbalance (`19.69%` Benign vs. `80.31%` Attack) without blocking legitimate traffic.

---

## 📁 Repository File Structure
* `01_network_data_audit.py` — Fetches the benchmark network intrusion dataset (`494,021` flows), constructs binary labels (`0 = Benign`, `1 = Anomaly`), audits class balance, and exports `data/network_traffic.csv`.
* `02_scaling_and_pca.py` — Performs stratified 80/20 splitting, fits Z-score scaling and PCA (`95%` variance) strictly on training data, and exports `results/step2_pca_variance.png`.
* `03_anomaly_classification.py` — Trains and benchmarks Balanced Logistic Regression against Balanced Random Forest on the 19 PCA components and exports `results/step3_confusion_matrices.png`.
* `aegisstat_demo.html` — Interactive browser-based visual workbench demonstrating 2D PCA subspace projection, Sigmoid log-odds, and threshold tradeoff dynamics.
* `results/` — High-resolution thesis visualizations (PCA variance scree plot and side-by-side confusion matrices).

---

## 📊 Experimental Results (98,805 Unseen Test Flows)

### 1. PCA Dimensionality Reduction Summary
* **Original Feature Space:** `38` numeric flow features
* **Compressed PCA Space:** `19` Principal Components (`50%` dimensionality reduction)
* **Cumulative Variance Retained:** `95.17%`

![PCA Explained Variance](results/step2_pca_variance.png)

### 2. Cost-Sensitive Model Benchmark
| Model | Accuracy | Benign Recall (Specificity) | Anomaly Precision | Anomaly Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Balanced Logistic Regression** | `98.97%` | `99.74%` | `99.94%` | `98.78%` | `99.35%` | `0.9966` |
| **Balanced Random Forest** | **`99.94%`** | **`99.92%`** | **`99.98%`** | **`99.95%`** | **`99.96%`** | **`0.9999`** |

![Confusion Matrices](results/step3_confusion_matrices.png)

---

## 🚀 How to Run
```bash
git clone [https://github.com/AungMyintMyat999/Network_Anomaly_Detection_Thesis.git](https://github.com/AungMyintMyat999/Network_Anomaly_Detection_Thesis.git)
cd Network_Anomaly_Detection_Thesis
pip install pandas numpy matplotlib scikit-learn

python 01_network_data_audit.py
python 02_scaling_and_pca.py
python 03_anomaly_classification.py
