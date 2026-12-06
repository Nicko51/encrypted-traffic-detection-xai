import os
import pickle
import numpy as np
import pandas as pd

# Run this file from:
# C:\1-Gihan\Learning\encrypted_traffic_detection\dashboard

LIVE_CSV = "wifi_flows.csv"
SPLITS_PKL = os.path.join("..", "data", "processed_splits.pkl")
MODEL_PKL = os.path.join("..", "models", "xgb_cic.pkl")

# Python CICFlowMeter -> CSE-CIC-IDS2018 feature-name mapping
RENAME = {
    "flow_duration": "Flow Duration",
    "tot_fwd_pkts": "Total Fwd Packets",
    "tot_bwd_pkts": "Total Backward Packets",
    "totlen_fwd_pkts": "Fwd Packets Length Total",
    "totlen_bwd_pkts": "Bwd Packets Length Total",
    "fwd_pkt_len_max": "Fwd Packet Length Max",
    "fwd_pkt_len_min": "Fwd Packet Length Min",
    "fwd_pkt_len_mean": "Fwd Packet Length Mean",
    "fwd_pkt_len_std": "Fwd Packet Length Std",
    "bwd_pkt_len_max": "Bwd Packet Length Max",
    "bwd_pkt_len_min": "Bwd Packet Length Min",
    "bwd_pkt_len_mean": "Bwd Packet Length Mean",
    "bwd_pkt_len_std": "Bwd Packet Length Std",
    "flow_byts_s": "Flow Bytes/s",
    "flow_pkts_s": "Flow Packets/s",
    "flow_iat_mean": "Flow IAT Mean",
    "flow_iat_std": "Flow IAT Std",
    "flow_iat_max": "Flow IAT Max",
    "flow_iat_min": "Flow IAT Min",
    "fwd_iat_tot": "Fwd IAT Total",
    "fwd_iat_mean": "Fwd IAT Mean",
    "fwd_iat_std": "Fwd IAT Std",
    "fwd_iat_max": "Fwd IAT Max",
    "fwd_iat_min": "Fwd IAT Min",
    "bwd_iat_tot": "Bwd IAT Total",
    "bwd_iat_mean": "Bwd IAT Mean",
    "bwd_iat_std": "Bwd IAT Std",
    "bwd_iat_max": "Bwd IAT Max",
    "bwd_iat_min": "Bwd IAT Min",
    "fwd_psh_flags": "Fwd PSH Flags",
    "bwd_psh_flags": "Bwd PSH Flags",
    "fwd_urg_flags": "Fwd URG Flags",
    "bwd_urg_flags": "Bwd URG Flags",
    "fwd_header_len": "Fwd Header Length",
    "bwd_header_len": "Bwd Header Length",
    "fwd_pkts_s": "Fwd Packets/s",
    "bwd_pkts_s": "Bwd Packets/s",
    "pkt_len_min": "Packet Length Min",
    "pkt_len_max": "Packet Length Max",
    "pkt_len_mean": "Packet Length Mean",
    "pkt_len_std": "Packet Length Std",
    "pkt_len_var": "Packet Length Variance",
    "fin_flag_cnt": "FIN Flag Count",
    "syn_flag_cnt": "SYN Flag Count",
    "rst_flag_cnt": "RST Flag Count",
    "psh_flag_cnt": "PSH Flag Count",
    "ack_flag_cnt": "ACK Flag Count",
    "urg_flag_cnt": "URG Flag Count",
    "cwr_flag_count": "CWE Flag Count",
    "ece_flag_cnt": "ECE Flag Count",
    "down_up_ratio": "Down/Up Ratio",
    "pkt_size_avg": "Avg Packet Size",
    "fwd_seg_size_avg": "Avg Fwd Segment Size",
    "bwd_seg_size_avg": "Avg Bwd Segment Size",
    "fwd_byts_b_avg": "Fwd Avg Bytes/Bulk",
    "fwd_pkts_b_avg": "Fwd Avg Packets/Bulk",
    "fwd_blk_rate_avg": "Fwd Avg Bulk Rate",
    "bwd_byts_b_avg": "Bwd Avg Bytes/Bulk",
    "bwd_pkts_b_avg": "Bwd Avg Packets/Bulk",
    "bwd_blk_rate_avg": "Bwd Avg Bulk Rate",
    "subflow_fwd_pkts": "Subflow Fwd Packets",
    "subflow_fwd_byts": "Subflow Fwd Bytes",
    "subflow_bwd_pkts": "Subflow Bwd Packets",
    "subflow_bwd_byts": "Subflow Bwd Bytes",
    "init_fwd_win_byts": "Init Fwd Win Bytes",
    "init_bwd_win_byts": "Init Bwd Win Bytes",
    "fwd_act_data_pkts": "Fwd Act Data Packets",
    "fwd_seg_size_min": "Fwd Seg Size Min",
    "active_mean": "Active Mean",
    "active_std": "Active Std",
    "active_max": "Active Max",
    "active_min": "Active Min",
    "idle_mean": "Idle Mean",
    "idle_std": "Idle Std",
    "idle_max": "Idle Max",
    "idle_min": "Idle Min",
}

print("Loading saved CIC preprocessing and XGBoost model...")
with open(SPLITS_PKL, "rb") as f:
    cic = pickle.load(f)
with open(MODEL_PKL, "rb") as f:
    model = pickle.load(f)

feature_names = list(cic["feature_names"])
scaler = cic["scaler"]

print("Model features:", len(feature_names))

df = pd.read_csv(LIVE_CSV)
print("Live CSV rows:", len(df))
print("Live CSV columns:", len(df.columns))

metadata_cols = ["src_ip", "dst_ip", "src_port", "dst_port", "protocol", "timestamp"]
present_metadata = [c for c in metadata_cols if c in df.columns]
print("Metadata columns:", present_metadata)

mapped = df.rename(columns=RENAME)

missing = [f for f in feature_names if f not in mapped.columns]
extra_after_mapping = [c for c in mapped.columns if c not in feature_names and c not in metadata_cols]

print("Mapped model features:", len(feature_names) - len(missing), "/", len(feature_names))
if missing:
    print("\nMISSING FEATURES:")
    for x in missing:
        print(" -", x)
    raise SystemExit("\nSTOP: Do not predict until all 76 model features are present.")

if extra_after_mapping:
    print("\nExtra non-model columns (ignored):", extra_after_mapping)

X_raw = mapped[feature_names].apply(pd.to_numeric, errors="coerce")
X_raw = X_raw.replace([np.inf, -np.inf], np.nan)

valid_mask = ~X_raw.isna().any(axis=1)
invalid_count = int((~valid_mask).sum())
if invalid_count:
    print(f"Dropping {invalid_count} flows containing NaN/Inf values.")

X_raw = X_raw.loc[valid_mask]
meta = df.loc[valid_mask, present_metadata].reset_index(drop=True)

if len(X_raw) == 0:
    raise SystemExit("No valid flows remain after cleaning.")

X_scaled = scaler.transform(X_raw)
proba = model.predict_proba(X_scaled)[:, 1]
pred = (proba >= 0.5).astype(int)

result = meta.copy()
result["prediction"] = np.where(pred == 1, "MALICIOUS", "BENIGN")
result["malicious_probability"] = np.round(proba * 100, 2)

print("\nPrediction summary")
print("------------------")
print("Valid flows:", len(result))
print("Benign:", int((pred == 0).sum()))
print("Malicious:", int((pred == 1).sum()))
print("Malicious rate:", round(float((pred == 1).mean() * 100), 2), "%")

print("\nFirst 20 predictions:")
print(result.head(20).to_string(index=False))

result.to_csv("wifi_predictions.csv", index=False)
print("\nSaved: wifi_predictions.csv")
print("\nNOTE: These are experimental live-network predictions.")
print("The Python CICFlowMeter extractor may not be numerically identical to the extractor used to create CSE-CIC-IDS2018.")
