from flask import Flask, render_template, jsonify, request, make_response
from flask_socketio import SocketIO, emit
import pickle, numpy as np, pandas as pd
import shap, threading, time, random, json, csv, io
import os, subprocess, tempfile, shutil
from plyer import notification
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from scapy.all import sniff, wrpcap, IP, get_if_addr

app = Flask(__name__)
app.config['SECRET_KEY'] = 'encrypted_traffic_detection'
socketio = SocketIO(app, cors_allowed_origins="*")

# ── Load models and data ──────────────────────────────────────
print("Loading models and data...")

with open('../data/processed_splits.pkl', 'rb') as f:
    cic = pickle.load(f)
with open('../data/hikari_splits.pkl', 'rb') as f:
    hikari = pickle.load(f)
with open('../models/xgb_cic.pkl', 'rb') as f:
    xgb_cic = pickle.load(f)
with open('../models/lgb_cic.pkl', 'rb') as f:
    lgb_cic = pickle.load(f)
with open('../models/mlp_cic.pkl', 'rb') as f:
    mlp_cic = pickle.load(f)
with open('../models/xgb_hikari_v2.pkl', 'rb') as f:
    xgb_hikari = pickle.load(f)
with open('../models/hikari_v2_threshold.pkl', 'rb') as f:
    hikari_threshold = pickle.load(f)

# ── Precompute SHAP ───────────────────────────────────────────
print("Computing SHAP values...")
np.random.seed(42)
idx = np.random.choice(len(cic['X_test']), size=200, replace=False)
X_shap = cic['X_test'][idx]
explainer_cic = shap.TreeExplainer(xgb_cic)
shap_values_cic = explainer_cic.shap_values(X_shap)

# ── Precompute metrics ────────────────────────────────────────
def get_metrics(model, X, y, threshold=0.5):
    proba = model.predict_proba(X)[:,1]
    preds = (proba >= threshold).astype(int)
    return {
        'accuracy':  round(accuracy_score(y, preds)*100, 2),
        'precision': round(precision_score(y, preds, zero_division=0)*100, 2),
        'recall':    round(recall_score(y, preds, zero_division=0)*100, 2),
        'f1':        round(f1_score(y, preds, zero_division=0)*100, 2),
        'roc_auc':   round(roc_auc_score(y, proba)*100, 2)
    }

print("Computing model metrics...")
metrics = {
    'xgb_cic':    get_metrics(xgb_cic,    cic['X_test'],    cic['y_test']),
    'lgb_cic':    get_metrics(lgb_cic,    cic['X_test'],    cic['y_test']),
    'mlp_cic':    get_metrics(mlp_cic,    cic['X_test'],    cic['y_test']),
    'xgb_hikari': get_metrics(xgb_hikari, hikari['X_test'], hikari['y_test'],
                              threshold=hikari_threshold),
}

feature_names = cic['feature_names']

# ── Global state ──────────────────────────────────────────────
live_running = False
wifi_running = False
alert_log    = []
notif_count  = 0

# Real Wi-Fi monitoring settings. This is an experimental extension to the thesis prototype.
WIFI_INTERFACE = os.environ.get('ETIDS_WIFI_INTERFACE', 'Wi-Fi')
WIFI_CAPTURE_SECONDS = int(os.environ.get('ETIDS_WIFI_WINDOW', '8'))
WIFI_MAX_FLOWS_PER_WINDOW = int(os.environ.get('ETIDS_WIFI_MAX_FLOWS', '60'))

# Python CICFlowMeter column names -> the exact CSE-CIC-IDS2018 feature names
# used by the saved scaler/model. This mapping was validated against the project's
# 76 saved CIC feature names before enabling live prediction.
LIVE_FEATURE_RENAME = {
    'flow_duration': 'Flow Duration',
    'tot_fwd_pkts': 'Total Fwd Packets',
    'tot_bwd_pkts': 'Total Backward Packets',
    'totlen_fwd_pkts': 'Fwd Packets Length Total',
    'totlen_bwd_pkts': 'Bwd Packets Length Total',
    'fwd_pkt_len_max': 'Fwd Packet Length Max',
    'fwd_pkt_len_min': 'Fwd Packet Length Min',
    'fwd_pkt_len_mean': 'Fwd Packet Length Mean',
    'fwd_pkt_len_std': 'Fwd Packet Length Std',
    'bwd_pkt_len_max': 'Bwd Packet Length Max',
    'bwd_pkt_len_min': 'Bwd Packet Length Min',
    'bwd_pkt_len_mean': 'Bwd Packet Length Mean',
    'bwd_pkt_len_std': 'Bwd Packet Length Std',
    'flow_byts_s': 'Flow Bytes/s',
    'flow_pkts_s': 'Flow Packets/s',
    'flow_iat_mean': 'Flow IAT Mean',
    'flow_iat_std': 'Flow IAT Std',
    'flow_iat_max': 'Flow IAT Max',
    'flow_iat_min': 'Flow IAT Min',
    'fwd_iat_tot': 'Fwd IAT Total',
    'fwd_iat_mean': 'Fwd IAT Mean',
    'fwd_iat_std': 'Fwd IAT Std',
    'fwd_iat_max': 'Fwd IAT Max',
    'fwd_iat_min': 'Fwd IAT Min',
    'bwd_iat_tot': 'Bwd IAT Total',
    'bwd_iat_mean': 'Bwd IAT Mean',
    'bwd_iat_std': 'Bwd IAT Std',
    'bwd_iat_max': 'Bwd IAT Max',
    'bwd_iat_min': 'Bwd IAT Min',
    'fwd_psh_flags': 'Fwd PSH Flags',
    'bwd_psh_flags': 'Bwd PSH Flags',
    'fwd_urg_flags': 'Fwd URG Flags',
    'bwd_urg_flags': 'Bwd URG Flags',
    'fwd_header_len': 'Fwd Header Length',
    'bwd_header_len': 'Bwd Header Length',
    'fwd_pkts_s': 'Fwd Packets/s',
    'bwd_pkts_s': 'Bwd Packets/s',
    'pkt_len_min': 'Packet Length Min',
    'pkt_len_max': 'Packet Length Max',
    'pkt_len_mean': 'Packet Length Mean',
    'pkt_len_std': 'Packet Length Std',
    'pkt_len_var': 'Packet Length Variance',
    'fin_flag_cnt': 'FIN Flag Count',
    'syn_flag_cnt': 'SYN Flag Count',
    'rst_flag_cnt': 'RST Flag Count',
    'psh_flag_cnt': 'PSH Flag Count',
    'ack_flag_cnt': 'ACK Flag Count',
    'urg_flag_cnt': 'URG Flag Count',
    'cwr_flag_count': 'CWE Flag Count',
    'ece_flag_cnt': 'ECE Flag Count',
    'down_up_ratio': 'Down/Up Ratio',
    'pkt_size_avg': 'Avg Packet Size',
    'fwd_seg_size_avg': 'Avg Fwd Segment Size',
    'bwd_seg_size_avg': 'Avg Bwd Segment Size',
    'fwd_byts_b_avg': 'Fwd Avg Bytes/Bulk',
    'fwd_pkts_b_avg': 'Fwd Avg Packets/Bulk',
    'fwd_blk_rate_avg': 'Fwd Avg Bulk Rate',
    'bwd_byts_b_avg': 'Bwd Avg Bytes/Bulk',
    'bwd_pkts_b_avg': 'Bwd Avg Packets/Bulk',
    'bwd_blk_rate_avg': 'Bwd Avg Bulk Rate',
    'subflow_fwd_pkts': 'Subflow Fwd Packets',
    'subflow_fwd_byts': 'Subflow Fwd Bytes',
    'subflow_bwd_pkts': 'Subflow Bwd Packets',
    'subflow_bwd_byts': 'Subflow Bwd Bytes',
    'init_fwd_win_byts': 'Init Fwd Win Bytes',
    'init_bwd_win_byts': 'Init Bwd Win Bytes',
    'fwd_act_data_pkts': 'Fwd Act Data Packets',
    'fwd_seg_size_min': 'Fwd Seg Size Min',
    'active_mean': 'Active Mean',
    'active_std': 'Active Std',
    'active_max': 'Active Max',
    'active_min': 'Active Min',
    'idle_mean': 'Idle Mean',
    'idle_std': 'Idle Std',
    'idle_max': 'Idle Max',
    'idle_min': 'Idle Min',
}

# ── Routes ────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/metrics')
def api_metrics():
    return jsonify(metrics)

@app.route('/api/shap_importance')
def api_shap_importance():
    mean_shap  = np.abs(shap_values_cic).mean(axis=0)
    sorted_idx = np.argsort(mean_shap)[::-1][:20]
    return jsonify({
        'features': [feature_names[i] for i in sorted_idx],
        'values':   [round(float(mean_shap[i]), 4) for i in sorted_idx]
    })

@app.route('/api/predict', methods=['POST'])
def api_predict():
    data     = request.json
    flow_idx = int(data.get('flow_idx', 0))
    X_flow   = cic['X_test'][flow_idx].reshape(1, -1)
    pred     = int(xgb_cic.predict(X_flow)[0])
    prob     = float(xgb_cic.predict_proba(X_flow)[0][1])
    sv       = explainer_cic.shap_values(X_flow)[0]
    sorted_i = np.argsort(np.abs(sv))[::-1][:10]
    explanation = [
        {
            'feature': feature_names[i],
            'shap':    round(float(sv[i]), 4),
            'value':   round(float(X_flow[0][i]), 4)
        }
        for i in sorted_i
    ]
    true_label = int(cic['y_test'].iloc[flow_idx])
    return jsonify({
        'prediction':  pred,
        'probability': round(prob * 100, 2),
        'true_label':  true_label,
        'explanation': explanation,
        'flow_idx':    flow_idx
    })

@app.route('/api/robustness')
def api_robustness():
    from sklearn.metrics import f1_score as f1
    cic_pkt_idx  = [cic['feature_names'].index(c) for c in cic['feature_names']
                    if any(kw in c.lower() for kw in ['len','length','size','byte'])]
    cic_time_idx = [cic['feature_names'].index(c) for c in cic['feature_names']
                    if any(kw in c.lower() for kw in ['iat','duration','active','idle'])]
    scenarios = {
        'Baseline':        (None, 0),
        'Padding +0.5 SD': (cic_pkt_idx, 0.5),
        'Padding +1.0 SD': (cic_pkt_idx, 1.0),
        'Jitter +0.5 SD':  (cic_time_idx, 0.5),
        'Jitter +1.0 SD':  (cic_time_idx, 1.0),
    }
    results     = []
    baseline_f1 = None
    for name, (cols, delta) in scenarios.items():
        X_obf = cic['X_test'].copy()
        if cols and delta:
            X_obf[:, cols] = X_obf[:, cols] + delta
        preds = xgb_cic.predict(X_obf)
        score = round(f1(cic['y_test'], preds, zero_division=0) * 100, 2)
        if baseline_f1 is None:
            baseline_f1 = score
        results.append({
            'scenario': name,
            'f1':       score,
            'drop':     round(baseline_f1 - score, 2)
        })
    return jsonify(results)

@app.route('/api/start_live', methods=['POST'])
def start_live():
    global live_running, wifi_running, alert_log, notif_count
    if wifi_running:
        return jsonify({'status': 'error', 'message': 'Stop the Real Wi-Fi scan first.'}), 409
    if live_running:
        return jsonify({'status': 'already_running'})
    alert_log = []
    notif_count = 0
    live_running = True
    socketio.emit('monitor_reset', {'mode': 'simulation'})
    thread = threading.Thread(target=live_detection_loop, daemon=True)
    thread.start()
    return jsonify({'status': 'started', 'mode': 'simulation'})

@app.route('/api/start_wifi', methods=['POST'])
def start_wifi():
    global live_running, wifi_running, alert_log, notif_count
    if live_running:
        return jsonify({'status': 'error', 'message': 'Stop the simulated Live Detection first.'}), 409
    if wifi_running:
        return jsonify({'status': 'already_running'})

    cicflowmeter_cmd = shutil.which('cicflowmeter')
    if not cicflowmeter_cmd:
        return jsonify({
            'status': 'error',
            'message': 'cicflowmeter command was not found in this Python environment.'
        }), 500

    try:
        local_ip = get_if_addr(WIFI_INTERFACE)
    except Exception as exc:
        return jsonify({
            'status': 'error',
            'message': f'Cannot open Wi-Fi interface {WIFI_INTERFACE!r}: {exc}'
        }), 500

    alert_log = []
    notif_count = 0
    wifi_running = True
    socketio.emit('monitor_reset', {'mode': 'wifi'})
    thread = threading.Thread(target=wifi_detection_loop, daemon=True)
    thread.start()
    return jsonify({
        'status': 'started',
        'mode': 'wifi',
        'interface': WIFI_INTERFACE,
        'local_ip': local_ip
    })

@app.route('/api/stop_live', methods=['POST'])
def stop_live():
    global live_running, wifi_running
    live_running = False
    wifi_running = False
    return jsonify({'status': 'stopped'})

@app.route('/api/alert_log')
def get_alert_log():
    return jsonify(alert_log[-50:])

@app.route('/api/export')
def export_data():
    if not alert_log:
        return jsonify({'error': 'No data to export. Run live detection first.'}), 400

    export_rows = []
    for alert in alert_log:
        export_rows.append({
            'Flow ID':         alert['id'],
            'Timestamp':       alert['timestamp'],
            'Prediction':      'MALICIOUS' if alert['prediction'] == 1 else 'BENIGN',
            'Confidence (%)':  alert['probability'],
            'True Label':      ('N/A' if alert.get('true_label') is None else
                                ('MALICIOUS' if alert['true_label'] == 1 else 'BENIGN')),
            'Correct':         ('N/A' if alert.get('correct') is None else
                                ('YES' if alert['correct'] else 'NO')),
            'Top SHAP Reason': alert['reason'],
        })

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=export_rows[0].keys())
    writer.writeheader()
    writer.writerows(export_rows)

    response = make_response(output.getvalue())
    response.headers['Content-Disposition'] = 'attachment; filename=live_detection_export.csv'
    response.headers['Content-Type'] = 'text/csv'
    return response

@app.route('/api/export_html')
def export_html():
    if not alert_log:
        return jsonify({'error': 'No data to export.'}), 400

    total     = len(alert_log)
    malicious = sum(1 for a in alert_log if a['prediction'] == 1)
    benign    = total - malicious
    labelled  = [a for a in alert_log if a.get('correct') is not None]
    correct   = sum(1 for a in labelled if a['correct'])
    accuracy  = round(correct / len(labelled) * 100, 2) if labelled else None
    real_mode = any(a.get('source') == 'wifi' for a in alert_log)

    rows_html = ''
    for alert in alert_log:
        is_mal  = alert['prediction'] == 1
        is_corr = alert.get('correct')
        bg      = '#1f0f0f' if is_mal else '#0f1f12'
        badge   = (
            f'<span style="background:{"#7f1d1d" if is_mal else "#14532d"};'
            f'color:{"#fca5a5" if is_mal else "#86efac"};'
            f'padding:2px 10px;border-radius:99px;font-size:12px;font-weight:700;">'
            f'{"MALICIOUS" if is_mal else "BENIGN"}</span>'
        )
        rows_html += f'''
        <tr style="background:{bg};border-bottom:1px solid #2d3748;">
          <td style="padding:8px 12px;color:#64748b">{alert["id"]}</td>
          <td style="padding:8px 12px;color:#94a3b8">{alert["timestamp"]}</td>
          <td style="padding:8px 12px">{badge}</td>
          <td style="padding:8px 12px;color:#63b3ed;font-weight:600">{alert["probability"]}%</td>
          <td style="padding:8px 12px;color:#94a3b8">
            {"N/A" if alert.get("true_label") is None else ("MALICIOUS" if alert["true_label"]==1 else "BENIGN")}
          </td>
          <td style="padding:8px 12px;color:{"#94a3b8" if is_corr is None else ("#22c55e" if is_corr else "#ef4444")}">
            {"N/A" if is_corr is None else ("YES" if is_corr else "NO")}
          </td>
          <td style="padding:8px 12px;color:#cbd5e1;font-size:13px">{alert["reason"]}</td>
        </tr>'''

    html = f'''<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<title>Encrypted Traffic Detection Report</title>
<style>
  body {{ font-family:"Segoe UI",sans-serif; background:#0f1117; color:#e2e8f0; margin:0; padding:2rem; }}
  h1   {{ color:#63b3ed; font-size:1.5rem; margin-bottom:0.3rem; }}
  .subtitle {{ color:#64748b; font-size:0.82rem; margin-bottom:2rem; }}
  .stats {{ display:grid; grid-template-columns:repeat(5,1fr); gap:1rem; margin-bottom:2rem; }}
  .stat {{ background:#1a1d2e; border:1px solid #2d3748; border-radius:10px; padding:1rem; text-align:center; }}
  .stat-val   {{ font-size:1.8rem; font-weight:700; color:#63b3ed; }}
  .stat-label {{ font-size:0.75rem; color:#64748b; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; background:#1a1d2e; border-radius:10px; overflow:hidden; font-size:13px; }}
  th    {{ background:#1F4E79; color:#fff; padding:10px 12px; text-align:left; font-size:12px; }}
  .footer {{ margin-top:2rem; color:#475569; font-size:0.75rem; text-align:center; line-height:1.8; }}
</style>
</head>
<body>
<h1>Encrypted Traffic Detection — Live Detection Report</h1>
<div class="subtitle">
  Privacy-Preserving Framework using Flow-Based Behaviour Analysis and Explainable AI (XAI)<br>
  Generated: {time.strftime("%Y-%m-%d %H:%M:%S")} | Model: XGBoost | Dataset: CSE-CIC-IDS2018
</div>
<div class="stats">
  <div class="stat">
    <div class="stat-val">{total}</div>
    <div class="stat-label">Total Flows</div>
  </div>
  <div class="stat">
    <div class="stat-val" style="color:#ef4444">{malicious}</div>
    <div class="stat-label">Malicious Detected</div>
  </div>
  <div class="stat">
    <div class="stat-val" style="color:#22c55e">{benign}</div>
    <div class="stat-label">Benign Flows</div>
  </div>
  <div class="stat">
    <div class="stat-val" style="color:#f59e0b">{(str(accuracy)+'%') if accuracy is not None else 'N/A'}</div>
    <div class="stat-label">{'Detection Accuracy' if accuracy is not None else 'Ground Truth'}</div>
  </div>
  <div class="stat">
    <div class="stat-val" style="color:#a855f7">
      {round(malicious/total*100,1) if total > 0 else 0}%
    </div>
    <div class="stat-label">Malicious Rate</div>
  </div>
</div>
<table>
  <thead>
    <tr>
      <th>Flow ID</th>
      <th>Timestamp</th>
      <th>Prediction</th>
      <th>Confidence</th>
      <th>True Label</th>
      <th>Correct</th>
      <th>SHAP Explanation (Top Feature)</th>
    </tr>
  </thead>
  <tbody>{rows_html}</tbody>
</table>
<div class="footer">
  Gihan S Kularathna (28999) | BSc (Hons) Computer Networks | NSBM Green University<br>
  Flow-level analysis; payload content is not inspected by the classifier. Privacy compliance depends on deployment context.<br>
  XGBoost Model | SHAP TreeExplainer | CSE-CIC-IDS2018 Dataset
</div>
</body>
</html>'''

    response = make_response(html)
    response.headers['Content-Disposition'] = 'attachment; filename=detection_report.html'
    response.headers['Content-Type'] = 'text/html'
    return response

# ── Live detection loop ───────────────────────────────────────
def live_detection_loop():
    global live_running, alert_log, notif_count

    mal_indices = [i for i, y in enumerate(cic['y_test']) if y == 1]
    ben_indices = [i for i, y in enumerate(cic['y_test']) if y == 0]
    flow_count  = 0

    while live_running:
        if random.random() < 0.20:
            idx = random.choice(mal_indices)
        else:
            idx = random.choice(ben_indices)

        X_flow = cic['X_test'][idx].reshape(1, -1)
        pred   = int(xgb_cic.predict(X_flow)[0])
        prob   = float(xgb_cic.predict_proba(X_flow)[0][1])
        true_y = int(cic['y_test'].iloc[idx])

        sv     = explainer_cic.shap_values(X_flow)[0]
        top_i  = int(np.argmax(np.abs(sv)))
        reason = f"{feature_names[top_i]} (SHAP: {sv[top_i]:+.3f})"

        flow_count += 1
        alert = {
            'id':          flow_count,
            'timestamp':   time.strftime('%H:%M:%S'),
            'prediction':  pred,
            'probability': round(prob * 100, 2),
            'true_label':  true_y,
            'reason':      reason,
            'correct':     pred == true_y,
            'source':      'simulation'
        }
        alert_log.append(alert)
        if len(alert_log) > 200:
            alert_log.pop(0)

        if pred == 1:
            notif_count += 1
            if notif_count % 5 == 1:
                try:
                    notification.notify(
                        title='MALICIOUS TRAFFIC DETECTED',
                        message=f'Confidence: {round(prob*100,2)}% | Reason: {reason}',
                        app_name='Encrypted Traffic IDS',
                        timeout=5
                    )
                except Exception:
                    pass

        socketio.emit('new_flow', alert)
        time.sleep(1.5)

# ── Experimental real Wi-Fi detection loop ───────────────────
def _emit_wifi_status(message, level='info'):
    socketio.emit('wifi_status', {'message': message, 'level': level})

def wifi_detection_loop():
    global wifi_running, alert_log, notif_count

    cicflowmeter_cmd = shutil.which('cicflowmeter')
    if not cicflowmeter_cmd:
        _emit_wifi_status('cicflowmeter command not found.', 'error')
        wifi_running = False
        return

    try:
        local_ip = get_if_addr(WIFI_INTERFACE)
    except Exception as exc:
        _emit_wifi_status(f'Wi-Fi interface error: {exc}', 'error')
        wifi_running = False
        return

    scaler = cic.get('scaler')
    if scaler is None:
        _emit_wifi_status('Saved CIC scaler was not found. Live prediction stopped.', 'error')
        wifi_running = False
        return

    _emit_wifi_status(
        f'Real Wi-Fi capture active on {WIFI_INTERFACE} ({local_ip}). '
        f'Capture window: {WIFI_CAPTURE_SECONDS}s.', 'ok'
    )

    flow_count = 0

    while wifi_running:
        pcap_path = None
        csv_path = None
        try:
            # Keep only IPv4 traffic to/from this laptop. No monitor mode is used.
            def own_ipv4(pkt):
                return IP in pkt and (pkt[IP].src == local_ip or pkt[IP].dst == local_ip)

            _emit_wifi_status(f'Capturing laptop traffic for {WIFI_CAPTURE_SECONDS} seconds...', 'info')
            packets = sniff(
                iface=WIFI_INTERFACE,
                timeout=WIFI_CAPTURE_SECONDS,
                store=True,
                lfilter=own_ipv4
            )

            if not wifi_running:
                break

            if not packets:
                _emit_wifi_status('No laptop IPv4 packets captured in this window.', 'warn')
                continue

            fd, pcap_path = tempfile.mkstemp(prefix='etids_wifi_', suffix='.pcap')
            os.close(fd)
            csv_path = pcap_path[:-5] + '.csv'
            wrpcap(pcap_path, packets)

            # The locally installed CICFlowMeter is used only to convert the temporary
            # packet capture into flow statistics. The temporary PCAP is deleted below.
            proc = subprocess.run(
                [cicflowmeter_cmd, '-f', pcap_path, '-c', csv_path],
                capture_output=True, text=True, timeout=max(60, WIFI_CAPTURE_SECONDS * 5)
            )
            if proc.returncode != 0:
                msg = (proc.stderr or proc.stdout or 'Unknown CICFlowMeter error').strip().splitlines()[-1]
                _emit_wifi_status(f'CICFlowMeter error: {msg}', 'error')
                time.sleep(1)
                continue

            if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
                _emit_wifi_status('No completed flows were produced in this window.', 'warn')
                continue

            live_df = pd.read_csv(csv_path)
            if live_df.empty:
                _emit_wifi_status('No completed flows were produced in this window.', 'warn')
                continue

            mapped = live_df.rename(columns=LIVE_FEATURE_RENAME)
            missing = [f for f in feature_names if f not in mapped.columns]
            if missing:
                _emit_wifi_status(
                    'Live feature mismatch. Missing: ' + ', '.join(missing[:8]) +
                    (' ...' if len(missing) > 8 else ''),
                    'error'
                )
                wifi_running = False
                break

            X_raw = mapped[feature_names].apply(pd.to_numeric, errors='coerce')
            X_raw = X_raw.replace([np.inf, -np.inf], np.nan)
            valid = ~X_raw.isna().any(axis=1)
            X_raw = X_raw.loc[valid]
            live_valid = live_df.loc[valid]

            if X_raw.empty:
                _emit_wifi_status('All extracted flows contained invalid numeric values.', 'warn')
                continue

            # Limit one window so the UI remains responsive on busy connections.
            if len(X_raw) > WIFI_MAX_FLOWS_PER_WINDOW:
                X_raw = X_raw.tail(WIFI_MAX_FLOWS_PER_WINDOW)
                live_valid = live_valid.tail(WIFI_MAX_FLOWS_PER_WINDOW)

            X_scaled = scaler.transform(X_raw)
            probas = xgb_cic.predict_proba(X_scaled)[:, 1]
            preds = (probas >= 0.5).astype(int)

            for row_pos in range(len(X_scaled)):
                if not wifi_running:
                    break

                X_flow = X_scaled[row_pos].reshape(1, -1)
                pred = int(preds[row_pos])
                prob = float(probas[row_pos])
                sv = explainer_cic.shap_values(X_flow)[0]
                top_i = int(np.argmax(np.abs(sv)))
                reason = f"{feature_names[top_i]} (SHAP: {sv[top_i]:+.3f})"

                flow_count += 1
                meta = live_valid.iloc[row_pos]
                alert = {
                    'id': flow_count,
                    'timestamp': time.strftime('%H:%M:%S'),
                    'prediction': pred,
                    'probability': round(prob * 100, 2),
                    'true_label': None,
                    'reason': reason,
                    'correct': None,
                    'source': 'wifi',
                    'src_ip': str(meta.get('src_ip', '')),
                    'dst_ip': str(meta.get('dst_ip', '')),
                    'src_port': str(meta.get('src_port', '')),
                    'dst_port': str(meta.get('dst_port', '')),
                    'protocol': str(meta.get('protocol', '')),
                }
                alert_log.append(alert)
                if len(alert_log) > 200:
                    alert_log.pop(0)

                if pred == 1:
                    notif_count += 1
                    if notif_count % 5 == 1:
                        try:
                            notification.notify(
                                title='EXPERIMENTAL LIVE WI-FI ALERT',
                                message=f'Malicious probability: {round(prob*100,2)}% | {reason}',
                                app_name='Encrypted Traffic IDS',
                                timeout=5
                            )
                        except Exception:
                            pass

                socketio.emit('new_flow', alert)

            _emit_wifi_status(
                f'Processed {len(X_scaled)} flow(s) from the latest Wi-Fi capture window.', 'ok'
            )

        except Exception as exc:
            _emit_wifi_status(f'Live Wi-Fi scan error: {type(exc).__name__}: {exc}', 'error')
            time.sleep(1)
        finally:
            # The temporary packet capture is not retained.
            for path in (pcap_path, csv_path):
                if path and os.path.exists(path):
                    try:
                        os.remove(path)
                    except OSError:
                        pass

    _emit_wifi_status('Real Wi-Fi scan stopped.', 'info')

if __name__ == '__main__':
    print("Dashboard ready at http://localhost:5000")
    socketio.run(app, debug=False, port=5000)