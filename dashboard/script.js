
const socket = io();
let liveStats = {total:0, mal:0, ben:0, correct:0};
let liveMode   = 'simulation';
let liveChart  = null;
let allMetrics = {};

// ── Page navigation ───────────────────────────────────────────
function showPage(name, btn) {
  document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
  document.getElementById('page-'+name).classList.add('active');
  btn.classList.add('active');
  if(name === 'shap')       loadShapGlobal();
  if(name === 'robustness') loadRobustness();
}

// ── Overview ──────────────────────────────────────────────────
let currentModel = 'xgb_cic';
const modelLabels = {
  xgb_cic:    'XGBoost (CIC-IDS2018)',
  lgb_cic:    'LightGBM (CIC-IDS2018)',
  mlp_cic:    'MLP Baseline (CIC-IDS2018)',
  xgb_hikari: 'XGBoost (HIKARI-2021)'
};

function switchModel(model, el) {
  currentModel = model;
  document.querySelectorAll('.model-tab').forEach(t => t.classList.remove('active'));
  el.classList.add('active');
  renderMetrics(allMetrics[model], model);
}

function renderMetrics(m, model) {
  const colors = {
    xgb_cic:'#3b82f6', lgb_cic:'#22c55e',
    mlp_cic:'#f59e0b', xgb_hikari:'#a855f7'
  };
  const color = colors[model];
  document.getElementById('metric-grid').innerHTML = `
    <div class="metric-card">
      <div class="metric-label">Accuracy</div>
      <div class="metric-value" style="color:${color}">${m.accuracy}%</div>
      <div class="metric-sub">${modelLabels[model]}</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Precision</div>
      <div class="metric-value" style="color:${color}">${m.precision}%</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Recall</div>
      <div class="metric-value" style="color:${color}">${m.recall}%</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">F1-Score</div>
      <div class="metric-value" style="color:${color}">${m.f1}%</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">ROC-AUC</div>
      <div class="metric-value" style="color:${color}">${m.roc_auc}%</div>
    </div>`;
}

function renderCharts(metrics) {
  const labels = ['XGBoost\n(CIC)','LightGBM\n(CIC)','MLP\n(CIC)','XGBoost\n(HIKARI)'];
  const colors = ['#3b82f6','#22c55e','#f59e0b','#a855f7'];

  new Chart(document.getElementById('chart-f1'), {
    type:'bar',
    data:{
      labels,
      datasets:[{
        label:'F1 Score (%)',
        data:[metrics.xgb_cic.f1, metrics.lgb_cic.f1,
              metrics.mlp_cic.f1, metrics.xgb_hikari.f1],
        backgroundColor: colors
      }]
    },
    options:{
      plugins:{legend:{display:false}},
      scales:{
        y:{min:0,max:100,ticks:{color:'#64748b'},grid:{color:'#1e2235'}},
        x:{ticks:{color:'#64748b'},grid:{color:'#1e2235'}}
      }
    }
  });

  new Chart(document.getElementById('chart-auc'), {
    type:'bar',
    data:{
      labels,
      datasets:[{
        label:'ROC-AUC (%)',
        data:[metrics.xgb_cic.roc_auc, metrics.lgb_cic.roc_auc,
              metrics.mlp_cic.roc_auc, metrics.xgb_hikari.roc_auc],
        backgroundColor: colors
      }]
    },
    options:{
      plugins:{legend:{display:false}},
      scales:{
        y:{min:90,max:100,ticks:{color:'#64748b'},grid:{color:'#1e2235'}},
        x:{ticks:{color:'#64748b'},grid:{color:'#1e2235'}}
      }
    }
  });

  new Chart(document.getElementById('chart-radar'), {
    type:'radar',
    data:{
      labels:['Accuracy','Precision','Recall','F1','ROC-AUC'],
      datasets:[
        {
          label:'XGBoost (CIC)',
          data:[metrics.xgb_cic.accuracy,metrics.xgb_cic.precision,
                metrics.xgb_cic.recall,  metrics.xgb_cic.f1,
                metrics.xgb_cic.roc_auc],
          borderColor:'#3b82f6',backgroundColor:'rgba(59,130,246,0.1)'
        },
        {
          label:'LightGBM (CIC)',
          data:[metrics.lgb_cic.accuracy,metrics.lgb_cic.precision,
                metrics.lgb_cic.recall,  metrics.lgb_cic.f1,
                metrics.lgb_cic.roc_auc],
          borderColor:'#22c55e',backgroundColor:'rgba(34,197,94,0.1)'
        },
        {
          label:'MLP (CIC)',
          data:[metrics.mlp_cic.accuracy,metrics.mlp_cic.precision,
                metrics.mlp_cic.recall,  metrics.mlp_cic.f1,
                metrics.mlp_cic.roc_auc],
          borderColor:'#f59e0b',backgroundColor:'rgba(245,158,11,0.1)'
        },
      ]
    },
    options:{
      scales:{r:{
        min:85,max:100,
        ticks:{color:'#64748b',backdropColor:'transparent'},
        grid:{color:'#2d3748'},
        pointLabels:{color:'#94a3b8'}
      }},
      plugins:{legend:{labels:{color:'#94a3b8'}}}
    }
  });
}

// ── SHAP Explorer ─────────────────────────────────────────────
let shapLoaded = false;
function loadShapGlobal() {
  if(shapLoaded) return;
  fetch('/api/shap_importance').then(r=>r.json()).then(data => {
    const max = Math.max(...data.values);
    document.getElementById('shap-global').innerHTML = data.features.map((f,i) => `
      <div class="shap-row">
        <div class="shap-feat" title="${f}">${f}</div>
        <div class="shap-track">
          <div class="shap-fill-pos" style="width:${(data.values[i]/max*100).toFixed(1)}%"></div>
        </div>
        <div class="shap-val" style="color:#3b82f6">${data.values[i].toFixed(4)}</div>
      </div>`).join('');
    shapLoaded = true;
  });
}

function predictFlow() {
  const idx = document.getElementById('flow-idx').value;
  fetch('/api/predict',{
    method:'POST',
    headers:{'Content-Type':'application/json'},
    body:JSON.stringify({flow_idx:idx})
  }).then(r=>r.json()).then(renderPrediction);
}

function randomFlow() {
  document.getElementById('flow-idx').value = Math.floor(Math.random()*998929);
  predictFlow();
}

function renderPrediction(data) {
  const isMal     = data.prediction === 1;
  const isCorrect = data.prediction === data.true_label;
  document.getElementById('pred-result').innerHTML = `
    <div class="pred-result ${isMal?'pred-malicious':'pred-benign'}">
      <div class="pred-label">${isMal?'🔴 MALICIOUS DETECTED':'🟢 BENIGN TRAFFIC'}</div>
      <div class="pred-prob">
        Confidence: ${data.probability}% |
        True Label: ${data.true_label===1?'Malicious':'Benign'} |
        ${isCorrect?'✓ Correct':'✗ Incorrect'}
      </div>
    </div>`;

  const max = Math.max(...data.explanation.map(e=>Math.abs(e.shap)));
  document.getElementById('shap-local').innerHTML = data.explanation.map(e => {
    const isPos = e.shap >= 0;
    const w     = (Math.abs(e.shap)/max*100).toFixed(1);
    return `<div class="shap-row">
      <div class="shap-feat" title="${e.feature}">${e.feature}</div>
      <div class="shap-track">
        <div class="${isPos?'shap-fill-pos':'shap-fill-neg'}" style="width:${w}%"></div>
      </div>
      <div class="shap-val" style="color:${isPos?'#3b82f6':'#ef4444'}">
        ${e.shap>0?'+':''}${e.shap.toFixed(4)}
      </div>
    </div>`;
  }).join('');
}

// ── Alert explanations dictionary ────────────────────────────
const attackExplanations = {
  'Init Fwd Win Bytes': {
    attack:'DDoS / Command-and-Control',
    meaning:'The initial TCP window size in this flow is abnormally small. Attackers deliberately configure small window sizes to manipulate connection behaviour and control the rate of data transfer. This is one of the strongest indicators of DDoS flooding and C2 beaconing traffic in encrypted network flows.'
  },
  'ECE Flag Count': {
    attack:'DDoS Flooding',
    meaning:'The ECE (Explicit Congestion Notification Echo) flag count is abnormally elevated in this flow. In normal HTTPS or web traffic, ECE flags appear very rarely. During DDoS flooding attacks, attackers ignore congestion signals from routers and continue flooding the target, causing the ECE flag count to spike well above normal levels.'
  },
  'Fwd Packet Length Max': {
    attack:'C2 Beaconing / Malware Communication',
    meaning:'The maximum forward packet length in this flow is unusually small. Malicious command-and-control beaconing traffic deliberately sends small, consistent packets to blend in and avoid triggering size-based detection rules. Small maximum packet sizes are a strong behavioural indicator of automated attack traffic operating over encrypted channels.'
  },
  'Bwd IAT Min': {
    attack:'Botnet / Automated Attack',
    meaning:'The minimum backward inter-arrival time is extremely short, meaning server responses arrived at near-machine speed with no natural human-like delay. Legitimate human-generated traffic has variable inter-arrival times. Bot-driven attack traffic responds at automated speeds, producing very low minimum inter-arrival times that distinguish it from normal encrypted sessions.'
  },
  'Fwd Seg Size Min': {
    attack:'Slow-Rate DoS Attack',
    meaning:'The minimum forward TCP segment size has been manipulated in this flow. Attackers adjust segment sizes in slow-rate DoS attacks to exhaust server resources gradually while maintaining a low enough packet rate to evade threshold-based detection systems. This technique specifically targets application-layer resource limits rather than bandwidth.'
  },
  'RST Flag Count': {
    attack:'Port Scanning / Network Reconnaissance',
    meaning:'The TCP RST (Reset) flag count is abnormally high in this flow. Large numbers of connection resets are produced by port scanning and network reconnaissance tools that probe the network for open services and vulnerabilities. This is a common early-stage attack behaviour preceding more targeted intrusion attempts.'
  },
  'Flow Duration': {
    attack:'Automated Attack / Connection Flooding',
    meaning:'The duration of this flow is very short. Malicious automated tools frequently open and close connections rapidly, producing unusually brief flow durations compared to legitimate user sessions. Short flow duration combined with other anomalous features is characteristic of connection flooding and scanning attacks.'
  },
  'Flow IAT Min': {
    attack:'DDoS / Botnet Traffic',
    meaning:'The minimum inter-arrival time between packets in this flow approaches zero. Human-generated network traffic has natural timing variation caused by user think-time and application processing. Near-zero inter-arrival times are a clear signature of automated, machine-speed attack traffic that is not generated by a human user.'
  },
  'Fwd Packets/s': {
    attack:'DDoS Flooding',
    meaning:'The forward packet transmission rate is abnormally high in this flow. A very high packets-per-second rate from a single flow is characteristic of flooding behaviour, where the attacker attempts to overwhelm network or server resources with a high volume of packets over an encrypted connection.'
  },
  'Init Bwd Win Bytes': {
    attack:'DoS / Session Manipulation',
    meaning:'The initial backward TCP window size is abnormally configured in this flow. Attackers manipulate backward window parameters to sustain attack connections and control server resource allocation without triggering standard signature-based detection rules that monitor only payload content.'
  },
  'Bwd Packet Length Std': {
    attack:'Web Application Attack',
    meaning:'High variance in the backward packet length distribution indicates irregular server response patterns caused by malicious request sequences. Legitimate web traffic tends to produce consistent response packet sizes for standard application interactions. High standard deviation in backward packet lengths suggests the server is responding abnormally to crafted malicious inputs.'
  },
  'Flow Bytes/s': {
    attack:'Data Exfiltration',
    meaning:'The byte transfer rate in this flow is abnormally high. A sudden spike in bytes per second from a single encrypted flow is consistent with data exfiltration activity, where an attacker transfers large volumes of sensitive data to an external server disguised within normal-looking encrypted traffic.'
  },
  'Fwd IAT Total': {
    attack:'Automated Attack Traffic',
    meaning:'The total forward inter-arrival time is very low, indicating that packets were transmitted in rapid succession with minimal gaps between them. This pattern is characteristic of automated attack tools operating at machine speed, as opposed to legitimate user-driven traffic which naturally contains pauses and variable timing.'
  },
  'Bwd IAT Total': {
    attack:'Automated Response / Botnet',
    meaning:'The total backward inter-arrival time is abnormally low, indicating that response packets arrived in rapid automated succession. This pattern is consistent with botnet command-and-control infrastructure that responds at machine speed, distinguishing it from legitimate server responses which have natural processing and transmission delays.'
  },
  'Fwd Header Length': {
    attack:'Protocol Manipulation',
    meaning:'The forward TCP header length shows unusual values in this flow. Malicious traffic sometimes manipulates TCP header fields to evade detection or to exploit protocol vulnerabilities. Abnormal header lengths can indicate crafted packets designed to bypass security controls.'
  }
};

function getExplanation(featureName, shapVal, probability) {
  const info      = attackExplanations[featureName];
  const direction = shapVal > 0 ? 'pushed toward MALICIOUS' : 'pushed toward BENIGN';

  let attackBadge = '';
  let meaningText = '';

  if(info) {
    attackBadge = `
      <div style="margin-bottom:12px">
        <span style="background:#7f1d1d;color:#fca5a5;padding:3px 12px;
          border-radius:99px;font-size:11px;font-weight:700;letter-spacing:.04em">
          ${info.attack}
        </span>
      </div>`;
    meaningText = `
      <p style="color:#e2e8f0;font-size:13px;line-height:1.75;margin-bottom:14px">
        ${info.meaning}
      </p>`;
  } else {
    meaningText = `
      <p style="color:#94a3b8;font-size:13px;line-height:1.75;margin-bottom:14px">
        This feature showed statistically abnormal values compared to benign traffic
        patterns in the training data, contributing significantly to the malicious
        classification decision.
      </p>`;
  }

  return `
    <div style="margin-bottom:14px;padding-bottom:14px;border-bottom:1px solid #2d3748">
      <div style="font-size:10px;color:#64748b;text-transform:uppercase;
        letter-spacing:.06em;margin-bottom:4px">Primary Detection Reason</div>
      <div style="font-size:16px;font-weight:700;color:#63b3ed;margin-bottom:4px">
        ${featureName}
      </div>
      <div style="font-size:12px;color:#94a3b8">
        SHAP value:
        <strong style="color:${shapVal>0?'#ef4444':'#22c55e'}">
          ${shapVal>0?'+':''}${shapVal.toFixed(3)}
        </strong>
        — ${direction}
      </div>
    </div>
    ${attackBadge}
    ${meaningText}
    <div style="background:#0f1117;border-radius:10px;padding:12px;
      font-size:12px;color:#94a3b8;line-height:1.7;margin-bottom:12px">
      <div style="color:#63b3ed;font-weight:600;margin-bottom:6px">
        Detection Confidence Analysis
      </div>
      Model confidence: <strong style="color:#f59e0b">${probability}%</strong> malicious.
      ${parseFloat(probability) > 95
        ? '<span style="color:#ef4444"> High-confidence alert. Immediate SOC investigation recommended.</span>'
        : '<span style="color:#f59e0b"> Moderate-confidence alert. Further verification advised before action.</span>'}
    </div>
    <div style="background:#0f1117;border-radius:10px;padding:12px;
      font-size:12px;color:#94a3b8;line-height:1.7">
      <div style="color:#63b3ed;font-weight:600;margin-bottom:6px">
        What is SHAP?
      </div>
      SHAP (SHapley Additive exPlanations) uses cooperative game theory to calculate
      exactly how much each network flow feature contributed to this detection decision.
      A positive SHAP value means the feature pushed the model toward classifying
      this flow as malicious. A negative value means it pushed toward benign.
      The larger the absolute value, the stronger the influence on the final decision.
      <br><br>
      <strong style="color:#63b3ed">Key principle:</strong> No packet payload was
      inspected at any stage. This detection is based entirely on flow-level
      statistical metadata, reducing privacy exposure; legal compliance still depends on the deployment context.
    </div>`;
}

function showAlertModal(featureName, shapVal, probability, prediction, timestamp) {
  if(prediction !== 1) return;

  const existing = document.getElementById('alert-modal');
  if(existing) existing.remove();

  const modal = document.createElement('div');
  modal.id = 'alert-modal';
  modal.style.cssText = `
    position:fixed;top:0;left:0;right:0;bottom:0;
    background:rgba(0,0,0,0.8);z-index:9999;
    display:flex;align-items:center;justify-content:center;`;
  modal.onclick = e => { if(e.target===modal) modal.remove(); };

  modal.innerHTML = `
    <div style="background:#1a1d2e;border:1px solid #dc2626;border-radius:16px;
      padding:1.5rem;max-width:540px;width:92%;max-height:88vh;overflow-y:auto;">

      <div style="display:flex;justify-content:space-between;align-items:flex-start;
        margin-bottom:1rem">
        <div>
          <div style="font-size:10px;color:#64748b;text-transform:uppercase;
            letter-spacing:.06em;margin-bottom:4px">Alert Detail — ${timestamp}</div>
          <div style="font-size:20px;font-weight:700;color:#ef4444">
            MALICIOUS FLOW DETECTED
          </div>
        </div>
        <button onclick="document.getElementById('alert-modal').remove()"
          style="background:#374151;border:none;color:#e2e8f0;border-radius:8px;
            padding:6px 14px;cursor:pointer;font-size:13px;flex-shrink:0;margin-left:1rem">
          Close
        </button>
      </div>

      <div style="height:1px;background:#2d3748;margin-bottom:1.25rem"></div>

      ${getExplanation(featureName, shapVal, probability)}

      <div style="height:1px;background:#2d3748;margin:1.25rem 0 1rem"></div>

      <div style="font-size:11px;color:#475569;text-align:center;line-height:1.8">
        Gihan S Kularathna (28999) | BSc (Hons) Computer Networks | NSBM Green University<br>
        Privacy-Preserving Framework using Flow-Based Analysis and Explainable AI (XAI)<br>
        No payload inspection by the classifier. Privacy compliance depends on deployment context.
      </div>
    </div>`;

  document.body.appendChild(modal);
}

// ── Export functions ──────────────────────────────────────────
function exportCSV() {
  if(liveStats.total === 0) {
    alert('Run live detection first before exporting.');
    return;
  }
  window.location.href = '/api/export';
}

function exportHTML() {
  if(liveStats.total === 0) {
    alert('Run live detection first before exporting.');
    return;
  }
  window.location.href = '/api/export_html';
}

// ── Live Monitor ──────────────────────────────────────────────
function ensureLiveChart() {
  if(liveChart) return;
  liveChart = new Chart(document.getElementById('chart-live'),{
    type:'line',
    data:{
      labels:[],
      datasets:[
        {label:'Malicious',data:[],borderColor:'#ef4444',
         backgroundColor:'rgba(239,68,68,0.1)',tension:.4},
        {label:'Benign',data:[],borderColor:'#22c55e',
         backgroundColor:'rgba(34,197,94,0.1)',tension:.4}
      ]
    },
    options:{
      animation:false,
      scales:{
        y:{min:0,ticks:{color:'#64748b'},grid:{color:'#1e2235'}},
        x:{ticks:{color:'#64748b',maxRotation:0},grid:{color:'#1e2235'}}
      },
      plugins:{legend:{labels:{color:'#94a3b8'}}}
    }
  });
}

function resetLiveUI(mode) {
  liveMode = mode;
  liveStats = {total:0, mal:0, ben:0, correct:0};
  document.getElementById('stat-total').textContent = '0';
  document.getElementById('stat-mal').textContent   = '0';
  document.getElementById('stat-ben').textContent   = '0';
  document.getElementById('stat-acc').textContent   = mode === 'wifi' ? '0%' : '0%';
  document.getElementById('stat-four-label').textContent =
    mode === 'wifi' ? 'Malicious Rate' : 'Detection Accuracy';
  document.getElementById('alert-feed').innerHTML = '';
  ensureLiveChart();
  liveChart.data.labels = [];
  liveChart.data.datasets.forEach(d => d.data = []);
  liveChart.update();
}

function setRunButtons(running) {
  document.getElementById('btn-start').disabled = running;
  document.getElementById('btn-wifi').disabled  = running;
  document.getElementById('btn-stop').disabled  = !running;
}

function startLive() {
  fetch('/api/start_live',{method:'POST'})
    .then(async r => ({ok:r.ok, data:await r.json()}))
    .then(({ok,data}) => {
      if(!ok || data.status === 'error') {
        alert(data.message || 'Could not start simulated detection.');
        return;
      }
      resetLiveUI('simulation');
      setRunButtons(true);
      const st = document.getElementById('live-status');
      st.textContent = 'SIMULATION: held-out CIC test flows';
      st.style.color = '#22c55e';
    })
    .catch(err => alert('Start error: '+err));
}

function startWifi() {
  fetch('/api/start_wifi',{method:'POST'})
    .then(async r => ({ok:r.ok, data:await r.json()}))
    .then(({ok,data}) => {
      if(!ok || data.status === 'error') {
        alert(data.message || 'Could not start Real Wi-Fi scan.');
        return;
      }
      resetLiveUI('wifi');
      setRunButtons(true);
      const st = document.getElementById('live-status');
      st.textContent = `REAL WI-FI: ${data.interface} (${data.local_ip})`;
      st.style.color = '#2dd4bf';
    })
    .catch(err => alert('Wi-Fi start error: '+err));
}

function stopLive() {
  fetch('/api/stop_live',{method:'POST'});
  setRunButtons(false);
  document.getElementById('live-status').textContent = 'Stopped';
  document.getElementById('live-status').style.color = '#64748b';
}

socket.on('monitor_reset', function(data) {
  resetLiveUI(data.mode || 'simulation');
});

socket.on('wifi_status', function(data) {
  if(liveMode !== 'wifi') return;
  const st = document.getElementById('live-status');
  st.textContent = data.message;
  const colors = {ok:'#2dd4bf', error:'#ef4444', warn:'#f59e0b', info:'#94a3b8'};
  st.style.color = colors[data.level] || '#94a3b8';
});

socket.on('new_flow', function(alert) {
  liveStats.total++;
  if(alert.prediction===1) liveStats.mal++;
  else                     liveStats.ben++;
  if(alert.correct === true) liveStats.correct++;

  document.getElementById('stat-total').textContent = liveStats.total;
  document.getElementById('stat-mal').textContent   = liveStats.mal;
  document.getElementById('stat-ben').textContent   = liveStats.ben;
  if(liveMode === 'wifi' || alert.source === 'wifi') {
    document.getElementById('stat-four-label').textContent = 'Malicious Rate';
    document.getElementById('stat-acc').textContent =
      Math.round(liveStats.mal/liveStats.total*100)+'%';
  } else {
    document.getElementById('stat-four-label').textContent = 'Detection Accuracy';
    document.getElementById('stat-acc').textContent =
      Math.round(liveStats.correct/liveStats.total*100)+'%';
  }

  const feed = document.getElementById('alert-feed');
  const item = document.createElement('div');
  item.className = `alert-item ${alert.prediction===1?'alert-malicious':'alert-benign'}`;

  const shapMatch = alert.reason.match(/SHAP: ([+-]?\d+\.\d+)/);
  const shapVal   = shapMatch ? parseFloat(shapMatch[1]) : 0;
  const featName  = alert.reason.split(' (SHAP:')[0].trim();

  if(alert.prediction === 1) {
    item.style.cursor = 'pointer';
    item.title        = 'Click for full explanation';
    item.onclick      = () => showAlertModal(
      featName, shapVal, alert.probability, alert.prediction, alert.timestamp
    );
  }

  item.innerHTML = `
    <span class="alert-time">${alert.timestamp}</span>
    <span class="alert-badge ${alert.prediction===1?'badge-mal':'badge-ben'}">
      ${alert.prediction===1?'MALICIOUS':'BENIGN'}
    </span>
    <span class="alert-prob">${alert.probability}%</span>
    <span class="alert-reason">${alert.reason}</span>
    <span style="font-size:0.7rem;color:#64748b">
      ${alert.prediction===1?'🔍':''}${alert.source==='wifi'?' LIVE':(alert.correct?'✓':'')}
    </span>`;

  feed.insertBefore(item, feed.firstChild);
  if(feed.children.length > 50) feed.removeChild(feed.lastChild);

  if(liveChart && liveStats.total % 5 === 0) {
    liveChart.data.labels.push(alert.timestamp);
    liveChart.data.datasets[0].data.push(liveStats.mal);
    liveChart.data.datasets[1].data.push(liveStats.ben);
    if(liveChart.data.labels.length > 20) {
      liveChart.data.labels.shift();
      liveChart.data.datasets.forEach(d => d.data.shift());
    }
    liveChart.update();
  }
});

// ── Robustness ────────────────────────────────────────────────
let robLoaded = false;
function loadRobustness() {
  if(robLoaded) return;
  fetch('/api/robustness').then(r=>r.json()).then(data => {
    const colors = ['#3b82f6','#ef4444','#dc2626','#f59e0b','#d97706'];
    document.getElementById('rob-bars').innerHTML = data.map((r,i) => `
      <div class="rob-bar-wrap">
        <div class="rob-label">
          <span>${r.scenario}</span>
          <span style="color:${i===0?'#22c55e':r.drop>20?'#ef4444':'#f59e0b'}">
            ${r.f1}%${i>0?' (drop: '+r.drop+'%)':''}
          </span>
        </div>
        <div class="rob-track">
          <div class="rob-fill" style="width:${r.f1}%;background:${colors[i]}"></div>
        </div>
      </div>`).join('');

    new Chart(document.getElementById('chart-rob'),{
      type:'bar',
      data:{
        labels:data.map(r=>r.scenario),
        datasets:[{
          label:'F1 Score (%)',
          data:data.map(r=>r.f1),
          backgroundColor:colors
        }]
      },
      options:{
        plugins:{legend:{display:false}},
        scales:{
          y:{min:0,max:100,ticks:{color:'#64748b'},grid:{color:'#1e2235'}},
          x:{ticks:{color:'#64748b',maxRotation:20},grid:{color:'#1e2235'}}
        }
      }
    });
    robLoaded = true;
  });
}

// ── Init ──────────────────────────────────────────────────────
fetch('/api/metrics').then(r=>r.json()).then(metrics => {
  allMetrics = metrics;
  renderMetrics(metrics['xgb_cic'],'xgb_cic');
  renderCharts(metrics);
});
