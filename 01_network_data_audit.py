# ── STEP 1: Import Libraries ──
import pandas as pd  # Manage tabular network traffic data
from sklearn.datasets import fetch_kddcup99  # Benchmark intrusion detection dataset

# ── STEP 2: Fetch Real Network Traffic Data ──
print("Fetching real network intrusion dataset (KDDCup99 10% subset)...")
kdd = fetch_kddcup99(percent10=True, random_state=42, as_frame=True)
df = kdd.frame.copy()  # Convert to DataFrame

# ── STEP 3: Decode Text & Create Binary Label ──
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].apply(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x)

# 0 = Benign (Normal traffic), 1 = Anomaly (Malicious attack)
df["is_attack"] = (df["labels"] != "normal.").astype(int)

# ── STEP 4: Keep Numeric Metrics & Audit Dataset ──
numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
clean_df = df[numeric_cols].copy()

print("\n=== NETWORK TRAFFIC AUDIT REPORT ===")
print(f"Total Connections         : {clean_df.shape[0]:,}")
print(f"Numeric Features + Target : {clean_df.shape[1]}")
print(f"Missing Values            : {clean_df.isnull().sum().sum()}")

counts = clean_df["is_attack"].value_counts()
print("\n=== CLASS DISTRIBUTION ===")
print(f"Benign / Normal (0) : {counts[0]:,} ({counts[0]/len(clean_df)*100:.2f}%)")
print(f"Anomaly / Attack (1): {counts[1]:,} ({counts[1]/len(clean_df)*100:.2f}%)")

clean_df.to_csv("data/network_traffic.csv", index=False)  # Save inside data/ folder
print("\nSaved clean dataset to: data/network_traffic.csv")