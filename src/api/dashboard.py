"""
Fraud Detection Web Dashboard — Production Grade SOC Interface
Serves at GET /dashboard
"""

from fastapi import APIRouter
from fastapi.responses import HTMLResponse

router = APIRouter()

_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>TelecomGuard — AI Fraud Detection</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap" rel="stylesheet">
<style>
/* ── Reset & Base ── */
*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
:root {
  --bg:        #0A0E1A;
  --card:      #111827;
  --border:    #1F2937;
  --border2:   #374151;
  --text:      #F9FAFB;
  --muted:     #9CA3AF;
  --muted2:    #6B7280;
  --purple:    #6366F1;
  --purple2:   #818CF8;
  --blue:      #3B82F6;
  --teal:      #10B981;
  --amber:     #F59E0B;
  --red:       #EF4444;
  --red2:      #FCA5A5;
  --green:     #10B981;
  --green2:    #6EE7B7;
}
html, body { height: 100%; overflow: hidden; }
body {
  background: var(--bg);
  color: var(--text);
  font-family: 'Inter', system-ui, sans-serif;
  font-size: 13px;
  line-height: 1.5;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: transparent; }
::-webkit-scrollbar-thumb { background: var(--border2); border-radius: 2px; }

/* ── Glass card ── */
.glass {
  background: rgba(17,24,39,0.7);
  backdrop-filter: blur(12px);
  -webkit-backdrop-filter: blur(12px);
  border: 1px solid var(--border);
  border-radius: 12px;
}

/* ─────────────── HEADER ─────────────── */
.header {
  height: 52px;
  display: flex; align-items: center;
  padding: 0 20px;
  background: rgba(10,14,26,0.95);
  border-bottom: 1px solid var(--border);
  gap: 16px; flex-shrink: 0;
  backdrop-filter: blur(20px);
}
.logo { display: flex; align-items: center; gap: 8px; }
.logo-icon { color: var(--purple); flex-shrink: 0; }
.logo-text { font-size: 15px; font-weight: 700; color: var(--text); }
.logo-sub { font-size: 10px; color: var(--muted); font-weight: 400; letter-spacing: .5px; text-transform: uppercase; }
.header-clock {
  flex: 1; text-align: center;
  font-size: 13px; font-weight: 500; font-variant-numeric: tabular-nums;
  color: var(--muted);
}
.header-clock span { color: var(--text); font-weight: 600; }
.api-status { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }
.pulse-dot {
  width: 8px; height: 8px; border-radius: 50%; background: var(--teal);
  box-shadow: 0 0 0 0 rgba(16,185,129,.4);
  animation: pulse-ring 2s ease-out infinite;
}
.pulse-dot.error { background: var(--red); box-shadow: 0 0 0 0 rgba(239,68,68,.4); }
@keyframes pulse-ring {
  0% { box-shadow: 0 0 0 0 rgba(16,185,129,.4); }
  70% { box-shadow: 0 0 0 8px rgba(16,185,129,0); }
  100% { box-shadow: 0 0 0 0 rgba(16,185,129,0); }
}

/* ─────────────── MAIN LAYOUT ─────────────── */
.main {
  display: grid;
  grid-template-columns: 300px 1fr;
  grid-template-rows: 1fr;
  height: calc(100vh - 52px - 200px);
  gap: 12px;
  padding: 12px;
}
.main-bottom {
  padding: 0 12px 12px;
  height: 200px;
}

/* ─────────────── LEFT COLUMN ─────────────── */
.left-col { overflow-y: auto; display: flex; flex-direction: column; gap: 10px; }

.section-label {
  font-size: 10px; font-weight: 600; letter-spacing: 1.2px;
  text-transform: uppercase; color: var(--muted2); margin-bottom: 8px;
}

/* Form */
.form-card { padding: 14px; }
.form-row { margin-bottom: 9px; }
.form-label { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; font-weight: 500; }
.form-input {
  width: 100%;
  background: rgba(255,255,255,.04);
  border: 1px solid var(--border);
  border-radius: 7px;
  color: var(--text);
  font-size: 12px;
  padding: 7px 10px;
  font-family: 'Inter', sans-serif;
  outline: none;
  transition: border-color .2s, box-shadow .2s;
  -webkit-appearance: none;
  appearance: none;
}
.form-input:focus {
  border-color: var(--purple);
  box-shadow: 0 0 0 3px rgba(99,102,241,.15);
}
.form-grid2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
select.form-input {
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='12' viewBox='0 0 24 24' fill='none' stroke='%239CA3AF' stroke-width='2'%3E%3Cpath d='M6 9l6 6 6-6'/%3E%3C/svg%3E");
  background-repeat: no-repeat;
  background-position: right 8px center;
  padding-right: 28px;
  cursor: pointer;
}
select.form-input option { background: #1F2937; }

/* Toggle */
.toggle-row { display: flex; align-items: center; justify-content: space-between; }
.toggle-wrap { display: flex; align-items: center; gap: 8px; }
.toggle { position: relative; width: 36px; height: 20px; cursor: pointer; }
.toggle input { opacity: 0; width: 0; height: 0; position: absolute; }
.toggle-track {
  position: absolute; inset: 0; border-radius: 20px;
  background: var(--border2); transition: background .2s;
}
.toggle input:checked ~ .toggle-track { background: var(--purple); }
.toggle-thumb {
  position: absolute; top: 3px; left: 3px;
  width: 14px; height: 14px; border-radius: 50%;
  background: #fff; transition: transform .2s;
}
.toggle input:checked ~ .toggle-thumb { transform: translateX(16px); }
.toggle-label { font-size: 11px; color: var(--muted); }

/* Submit button */
.btn-submit {
  width: 100%; padding: 10px; margin-top: 4px;
  background: linear-gradient(135deg, #6366F1, #8B5CF6);
  border: none; border-radius: 8px;
  color: #fff; font-size: 13px; font-weight: 600;
  cursor: pointer; letter-spacing: .3px;
  transition: opacity .2s, transform .15s, box-shadow .2s;
  display: flex; align-items: center; justify-content: center; gap: 8px;
  font-family: 'Inter', sans-serif;
  box-shadow: 0 4px 15px rgba(99,102,241,.3);
}
.btn-submit:hover { opacity: .92; box-shadow: 0 6px 20px rgba(99,102,241,.45); }
.btn-submit:active { transform: scale(.98); }
.btn-submit:disabled { opacity: .45; cursor: not-allowed; transform: none; }
.spinner {
  width: 14px; height: 14px; border: 2px solid rgba(255,255,255,.3);
  border-top-color: #fff; border-radius: 50%;
  animation: spin .6s linear infinite; display: none;
}
.btn-submit.loading .spinner { display: block; }
.btn-submit.loading .btn-text { opacity: .7; }

/* Presets */
.presets-card { padding: 12px; }
.preset-btn {
  width: 100%; padding: 8px 12px; border-radius: 7px;
  font-size: 12px; font-weight: 500; cursor: pointer;
  border: 1px solid; display: flex; align-items: center; gap: 8px;
  margin-bottom: 6px; transition: all .2s; font-family: 'Inter', sans-serif;
  background: transparent;
}
.preset-btn:last-child { margin-bottom: 0; }
.preset-normal { border-color: rgba(16,185,129,.4); color: var(--teal); }
.preset-normal:hover { background: rgba(16,185,129,.08); }
.preset-irsf   { border-color: rgba(239,68,68,.4);  color: var(--red); }
.preset-irsf:hover   { background: rgba(239,68,68,.08); }
.preset-sim    { border-color: rgba(245,158,11,.4); color: var(--amber); }
.preset-sim:hover    { background: rgba(245,158,11,.08); }

/* ── Threshold card ── */
.threshold-card { padding: 12px 14px; }
.threshold-dot {
  display: inline-block; width: 7px; height: 7px; border-radius: 50%;
  margin-right: 5px; flex-shrink: 0;
}
.threshold-dot-amber { background: #F59E0B; box-shadow: 0 0 5px rgba(245,158,11,.6); }
.threshold-dot-red   { background: #EF4444; box-shadow: 0 0 5px rgba(239,68,68,.6); }
.threshold-label-row { display: flex; align-items: center; margin-bottom: 4px; }
/* hide browser spin arrows */
.threshold-input { -moz-appearance: textfield; }
.threshold-input::-webkit-inner-spin-button,
.threshold-input::-webkit-outer-spin-button { -webkit-appearance: none; margin: 0; }
/* live preview strip */
.threshold-preview {
  margin-top: 10px; padding: 7px 10px;
  background: rgba(255,255,255,.03);
  border: 1px solid var(--border);
  border-radius: 7px;
  font-size: 11px; font-variant-numeric: tabular-nums;
  display: flex; align-items: center; justify-content: space-between;
  min-height: 30px; gap: 8px;
}
.preview-lbl  { color: var(--muted2); white-space: nowrap; }
.preview-val  { font-weight: 700; letter-spacing: .3px; text-align: right; }
.prev-normal     { color: #6EE7B7; }
.prev-suspicious { color: #FCD34D; }
.prev-fraud      { color: #FCA5A5; }
.prev-idle       { color: var(--muted2); font-style: italic; font-weight: 400; }

/* ─────────────── RIGHT COLUMN ─────────────── */
.right-col { display: flex; flex-direction: column; gap: 10px; overflow: hidden; }

/* Gauge row */
.gauge-row { display: flex; gap: 10px; flex-shrink: 0; }

/* SVG Gauge */
.gauge-card {
  padding: 16px 20px;
  display: flex; flex-direction: column; align-items: center;
  width: 200px; flex-shrink: 0;
}
.gauge-svg-wrap { position: relative; width: 160px; height: 90px; }
.gauge-svg-wrap svg { overflow: visible; }
.gauge-center-text {
  position: absolute; bottom: 0; left: 50%; transform: translateX(-50%);
  text-align: center; pointer-events: none;
}
.gauge-score-num {
  font-size: 26px; font-weight: 800; font-variant-numeric: tabular-nums;
  line-height: 1; color: var(--text);
  transition: color .4s;
}
.gauge-score-lbl { font-size: 10px; color: var(--muted); font-weight: 500; letter-spacing: .5px; text-transform: uppercase; }

/* Decision banner */
.decision-card {
  flex: 1;
  display: flex; align-items: center; justify-content: center;
  border-radius: 10px; border: 1px solid var(--border);
  height: 100%;
  transition: all .4s ease;
  overflow: hidden; position: relative;
}
.decision-idle { background: rgba(17,24,39,.5); }
.decision-normal {
  background: linear-gradient(135deg, #064E3B, #065F46);
  border-color: rgba(16,185,129,.5);
}
.decision-suspicious {
  background: linear-gradient(135deg, #78350F, #92400E);
  border-color: rgba(245,158,11,.5);
}
.decision-fraud {
  background: linear-gradient(135deg, #7F1D1D, #991B1B);
  border-color: rgba(239,68,68,.6);
  animation: fraud-pulse 1.5s ease-in-out infinite;
}
@keyframes fraud-pulse {
  0%,100% { box-shadow: 0 0 0 0 rgba(239,68,68,.0); }
  50% { box-shadow: 0 0 20px 4px rgba(239,68,68,.25); }
}
.decision-content { text-align: center; z-index: 1; }
.decision-icon { font-size: 22px; margin-bottom: 4px; }
.decision-title { font-size: 16px; font-weight: 700; letter-spacing: .5px; }
.decision-sub { font-size: 11px; opacity: .75; margin-top: 2px; }

/* Model bars row */
.models-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; flex-shrink: 0; }
.model-card { padding: 12px 14px; }
.model-name { font-size: 11px; font-weight: 600; color: var(--muted); margin-bottom: 8px; letter-spacing: .3px; }
.model-pct { font-size: 20px; font-weight: 800; font-variant-numeric: tabular-nums; margin-bottom: 6px; }
.bar-track { height: 5px; background: rgba(255,255,255,.07); border-radius: 3px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 3px; width: 0%; transition: width .6s cubic-bezier(.4,0,.2,1); }
.bar-purple { background: linear-gradient(90deg, #6366F1, #8B5CF6); }
.bar-blue   { background: linear-gradient(90deg, #3B82F6, #60A5FA); }
.bar-teal   { background: linear-gradient(90deg, #10B981, #34D399); }

/* Rules row */
.rules-card { padding: 12px 14px; flex-shrink: 0; }
.rules-wrap { display: flex; flex-wrap: wrap; gap: 6px; min-height: 26px; align-items: center; }
.badge {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 4px 10px; border-radius: 100px;
  font-size: 11px; font-weight: 600; letter-spacing: .2px;
}
.badge-fraud   { background: rgba(239,68,68,.15); border: 1px solid rgba(239,68,68,.4); color: #FCA5A5; }
.badge-geo     { background: rgba(245,158,11,.12); border: 1px solid rgba(245,158,11,.35); color: #FCD34D; }
.badge-info    { background: rgba(99,102,241,.12); border: 1px solid rgba(99,102,241,.35); color: #A5B4FC; }
.badge-safe    { background: rgba(16,185,129,.12); border: 1px solid rgba(16,185,129,.35); color: #6EE7B7; }
.badge-muted   { color: var(--muted2); font-size: 12px; }

/* Metadata */
.meta-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; flex-shrink: 0; }
.meta-card { padding: 10px 12px; }
.meta-label { font-size: 10px; color: var(--muted2); font-weight: 500; letter-spacing: .8px; text-transform: uppercase; margin-bottom: 4px; }
.meta-value { font-size: 13px; font-weight: 600; font-variant-numeric: tabular-nums; color: var(--text); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }

/* ─────────────── HISTORY TABLE ─────────────── */
.history-card { padding: 10px 14px; height: 100%; display: flex; flex-direction: column; }
table { width: 100%; border-collapse: collapse; }
th {
  font-size: 10px; font-weight: 600; letter-spacing: .8px; text-transform: uppercase;
  color: var(--muted2); padding: 0 8px 8px; text-align: left;
}
td { padding: 6px 8px; font-size: 11px; border-top: 1px solid rgba(31,41,55,.7); }
tbody tr { transition: background .15s; }
tbody tr:hover td { background: rgba(255,255,255,.025); }
tbody tr.row-new td { animation: slide-in .35s ease; }
@keyframes slide-in {
  from { opacity: 0; transform: translateY(-8px); }
  to   { opacity: 1; transform: translateY(0); }
}
.chip {
  display: inline-block; padding: 2px 8px; border-radius: 100px;
  font-size: 10px; font-weight: 700; letter-spacing: .3px;
}
.chip-fraud      { background: rgba(239,68,68,.2); color: #FCA5A5; border: 1px solid rgba(239,68,68,.35); }
.chip-suspicious { background: rgba(245,158,11,.15); color: #FCD34D; border: 1px solid rgba(245,158,11,.3); }
.chip-normal     { background: rgba(16,185,129,.12); color: #6EE7B7; border: 1px solid rgba(16,185,129,.3); }
.mini-bar-wrap { width: 60px; background: rgba(255,255,255,.07); border-radius: 3px; height: 4px; overflow: hidden; }
.mini-bar { height: 100%; border-radius: 3px; }
td.mono { font-family: 'SF Mono', 'Fira Code', monospace; font-size: 10px; color: var(--muted); }
.tbl-score { display: flex; flex-direction: column; gap: 3px; }
.tbl-score-num { font-variant-numeric: tabular-nums; font-weight: 700; font-size: 11px; }

/* ─────────────── TOAST ─────────────── */
#toast {
  position: fixed; bottom: 20px; right: 20px; z-index: 9999;
  padding: 12px 16px; border-radius: 10px;
  background: rgba(239,68,68,.15); border: 1px solid rgba(239,68,68,.4);
  color: #FCA5A5; font-size: 12px; font-weight: 500;
  max-width: 340px; backdrop-filter: blur(12px);
  transform: translateY(80px); opacity: 0;
  transition: transform .3s ease, opacity .3s ease;
  pointer-events: none;
}
#toast.show { transform: translateY(0); opacity: 1; }

/* ─────────────── SPINNER ─────────────── */
@keyframes spin { to { transform: rotate(360deg); } }

/* ─────────────── RESPONSIVE ─────────────── */
@media (max-width: 768px) {
  html, body { overflow: auto; height: auto; }
  .main { grid-template-columns: 1fr; height: auto; }
  .main-bottom { height: auto; }
  .models-row { grid-template-columns: 1fr; }
  .meta-row   { grid-template-columns: 1fr 1fr; }
  .gauge-row  { flex-direction: column; }
  .gauge-card { width: 100%; }
}
</style>
</head>
<body>

<!-- ── HEADER ── -->
<header class="header">
  <div class="logo">
    <svg class="logo-icon" width="26" height="26" viewBox="0 0 24 24" fill="none">
      <path d="M12 2L3 7v5c0 5.25 3.75 10.15 9 11.35C17.25 22.15 21 17.25 21 12V7L12 2z" fill="rgba(99,102,241,.2)" stroke="#6366F1" stroke-width="1.5" stroke-linejoin="round"/>
      <path d="M9 12l2 2 4-4" stroke="#6366F1" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
    </svg>
    <div>
      <div class="logo-text">TelecomGuard</div>
      <div class="logo-sub">AI Fraud Detection</div>
    </div>
  </div>

  <div class="header-clock">
    <span id="live-clock">--:--:--</span> &nbsp;·&nbsp; <span id="live-date">---</span>
  </div>

  <div class="api-status">
    <div class="pulse-dot" id="api-dot"></div>
    <span id="api-label">API Connected</span>
  </div>
</header>

<!-- ── MAIN GRID ── -->
<div class="main">

  <!-- LEFT: Form -->
  <div class="left-col">

    <div class="glass form-card">
      <div class="section-label">CDR Event</div>

      <div class="form-row">
        <label class="form-label">Caller MSISDN</label>
        <input class="form-input" id="caller_id" value="+212612345678">
      </div>
      <div class="form-row">
        <label class="form-label">Receiver MSISDN</label>
        <input class="form-input" id="receiver_id" value="+212712345679">
      </div>
      <div class="form-row">
        <label class="form-label">Timestamp</label>
        <input class="form-input" id="timestamp" type="datetime-local">
      </div>

      <div class="form-grid2">
        <div class="form-row">
          <label class="form-label">Duration (sec)</label>
          <input class="form-input" id="call_duration_sec" type="number" value="120" min="0" max="86400">
        </div>
        <div class="form-row">
          <label class="form-label">Call Type</label>
          <select class="form-input" id="call_type">
            <option value="VOICE">VOICE</option>
            <option value="SMS">SMS</option>
            <option value="DATA">DATA</option>
          </select>
        </div>
      </div>

      <div class="form-grid2">
        <div class="form-row">
          <label class="form-label">Tower ID</label>
          <input class="form-input" id="cell_tower_id" value="TOWER_001">
        </div>
        <div class="form-row">
          <label class="form-label">Country</label>
          <input class="form-input" id="country_code" value="MA" maxlength="3">
        </div>
      </div>

      <div class="form-grid2">
        <div class="form-row">
          <label class="form-label">Latitude</label>
          <input class="form-input" id="latitude" type="number" step="0.0001" value="33.5731">
        </div>
        <div class="form-row">
          <label class="form-label">Longitude</label>
          <input class="form-input" id="longitude" type="number" step="0.0001" value="-7.5898">
        </div>
      </div>

      <div class="form-row toggle-row" style="margin-top:4px;">
        <span class="form-label" style="margin:0">Roaming</span>
        <div class="toggle-wrap">
          <label class="toggle">
            <input type="checkbox" id="roaming_flag">
            <div class="toggle-track"></div>
            <div class="toggle-thumb"></div>
          </label>
          <span class="toggle-label" id="roaming-lbl">Domestic</span>
        </div>
      </div>

      <button class="btn-submit" id="submitBtn" onclick="handleSubmit()">
        <div class="spinner" id="spinner"></div>
        <span class="btn-text">Analyze Event</span>
      </button>
    </div>

    <div class="glass presets-card">
      <div class="section-label">Quick Presets</div>
      <button class="preset-btn preset-normal" onclick="loadPreset('normal')">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>
        Normal Domestic Call
      </button>
      <button class="preset-btn preset-irsf" onclick="loadPreset('irsf')">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>
        IRSF Attack
      </button>
      <button class="preset-btn preset-sim" onclick="loadPreset('sim')">
        <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><rect x="5" y="2" width="14" height="20" rx="2"/><path d="M15 2v6H9V2"/></svg>
        SIM Swap
      </button>
    </div>

    <!-- Threshold controls -->
    <div class="glass threshold-card">
      <div class="section-label">Seuil de Détection</div>
      <div class="form-grid2">
        <div class="form-row">
          <div class="threshold-label-row">
            <span class="threshold-dot threshold-dot-amber"></span>
            <label class="form-label" style="margin:0">Seuil SUSPICIOUS</label>
          </div>
          <input class="form-input threshold-input" id="thresh_suspicious"
                 type="number" min="0.01" max="0.99" step="0.01" value="0.55"
                 oninput="updatePreview()">
        </div>
        <div class="form-row">
          <div class="threshold-label-row">
            <span class="threshold-dot threshold-dot-red"></span>
            <label class="form-label" style="margin:0">Seuil FRAUD</label>
          </div>
          <input class="form-input threshold-input" id="thresh_fraud"
                 type="number" min="0.01" max="0.99" step="0.01" value="0.75"
                 oninput="updatePreview()">
        </div>
      </div>
      <div class="threshold-preview">
        <span class="preview-lbl">Aperçu live</span>
        <span class="preview-val prev-idle" id="preview-result">Aucun score encore</span>
      </div>
    </div>

  </div>

  <!-- RIGHT: Results -->
  <div class="right-col">

    <!-- Gauge + Decision -->
    <div class="gauge-row" style="flex:0 0 auto;">
      <!-- SVG Arc Gauge -->
      <div class="glass gauge-card">
        <div class="section-label" style="text-align:center">Fraud Score</div>
        <div class="gauge-svg-wrap">
          <svg width="160" height="90" viewBox="0 0 160 90">
            <defs>
              <linearGradient id="arc-grad" x1="0%" y1="0%" x2="100%" y2="0%">
                <stop offset="0%"   stop-color="#10B981"/>
                <stop offset="50%"  stop-color="#F59E0B"/>
                <stop offset="100%" stop-color="#EF4444"/>
              </linearGradient>
              <clipPath id="arc-clip">
                <rect id="arc-clip-rect" x="0" y="0" width="0" height="90"/>
              </clipPath>
            </defs>
            <!-- Track -->
            <path id="gauge-track"
              d="M 16 80 A 64 64 0 0 1 144 80"
              fill="none" stroke="rgba(255,255,255,.07)" stroke-width="10" stroke-linecap="round"/>
            <!-- Colored fill (clipped) -->
            <path id="gauge-fill"
              d="M 16 80 A 64 64 0 0 1 144 80"
              fill="none" stroke="url(#arc-grad)" stroke-width="10" stroke-linecap="round"
              stroke-dasharray="201" stroke-dashoffset="201"
              style="transition: stroke-dashoffset .7s cubic-bezier(.4,0,.2,1);"/>
            <!-- Needle dot -->
            <circle id="gauge-dot" cx="80" cy="80" r="5"
              fill="#fff" opacity="0"
              style="transition: cx .7s cubic-bezier(.4,0,.2,1), cy .7s cubic-bezier(.4,0,.2,1), opacity .3s;"/>
          </svg>
          <div class="gauge-center-text">
            <div class="gauge-score-num" id="gauge-num">—</div>
            <div class="gauge-score-lbl">score</div>
          </div>
        </div>
      </div>

      <!-- Decision banner -->
      <div class="decision-card decision-idle" id="decision-card">
        <div class="decision-content">
          <div class="decision-icon" id="decision-icon">🛡️</div>
          <div class="decision-title" id="decision-title">Awaiting Analysis</div>
          <div class="decision-sub" id="decision-sub">Submit a CDR event to detect fraud</div>
        </div>
      </div>
    </div>

    <!-- Model score bars -->
    <div class="models-row" style="flex:0 0 auto;">
      <div class="glass model-card">
        <div class="model-name">IsolationForest</div>
        <div class="model-pct" id="pct-if" style="color:#818CF8">—</div>
        <div class="bar-track"><div class="bar-fill bar-purple" id="bar-if"></div></div>
      </div>
      <div class="glass model-card">
        <div class="model-name">Autoencoder</div>
        <div class="model-pct" id="pct-ae" style="color:#60A5FA">—</div>
        <div class="bar-track"><div class="bar-fill bar-blue" id="bar-ae"></div></div>
      </div>
      <div class="glass model-card">
        <div class="model-name">GraphSAGE</div>
        <div class="model-pct" id="pct-gnn" style="color:#34D399">—</div>
        <div class="bar-track"><div class="bar-fill bar-teal" id="bar-gnn"></div></div>
      </div>
    </div>

    <!-- Rules -->
    <div class="glass rules-card" style="flex:0 0 auto;">
      <div class="section-label">Triggered Rules</div>
      <div class="rules-wrap" id="rules-wrap">
        <span class="badge-muted">No event analyzed yet</span>
      </div>
    </div>

    <!-- Metadata -->
    <div class="meta-row" style="flex:0 0 auto;">
      <div class="glass meta-card">
        <div class="meta-label">Request ID</div>
        <div class="meta-value" id="meta-rid" style="font-size:11px;font-family:monospace;">—</div>
      </div>
      <div class="glass meta-card">
        <div class="meta-label">Latency</div>
        <div class="meta-value" id="meta-lat" style="color:#60A5FA">—</div>
      </div>
      <div class="glass meta-card">
        <div class="meta-label">Analyzed At</div>
        <div class="meta-value" id="meta-time" style="font-size:11px;">—</div>
      </div>
    </div>

  </div>
</div>

<!-- ── HISTORY ── -->
<div class="main-bottom">
  <div class="glass history-card">
    <div class="section-label" style="margin-bottom:6px;">Event History <span style="color:var(--muted2);font-weight:400;letter-spacing:0;">— last 10</span></div>
    <div style="overflow-y:auto;flex:1;">
      <table>
        <thead>
          <tr>
            <th>Time</th>
            <th>Caller ID</th>
            <th>Country</th>
            <th>Type</th>
            <th>Duration</th>
            <th>Score</th>
            <th>Decision</th>
            <th>Rules</th>
            <th>Latency</th>
          </tr>
        </thead>
        <tbody id="history-body">
          <tr><td colspan="9" style="color:var(--muted2);text-align:center;padding:16px 0;">No events analyzed yet</td></tr>
        </tbody>
      </table>
    </div>
  </div>
</div>

<!-- ── TOAST ── -->
<div id="toast"></div>

<script>
// ── Clock ──
function updateClock() {
  const now = new Date();
  document.getElementById('live-clock').textContent =
    now.toLocaleTimeString('en-GB', { hour12: false });
  document.getElementById('live-date').textContent =
    now.toLocaleDateString('en-GB', { weekday: 'short', year: 'numeric', month: 'short', day: 'numeric' });
}
updateClock();
setInterval(updateClock, 1000);

// ── Init timestamp ──
(function() {
  const now = new Date(); now.setSeconds(0, 0);
  document.getElementById('timestamp').value = now.toISOString().slice(0, 16);
})();

// ── Roaming toggle label ──
document.getElementById('roaming_flag').addEventListener('change', function() {
  document.getElementById('roaming-lbl').textContent = this.checked ? 'Roaming' : 'Domestic';
});

// ── API health check ──
async function checkApiHealth() {
  try {
    const r = await fetch('/health', { signal: AbortSignal.timeout(3000) });
    const ok = r.ok;
    document.getElementById('api-dot').className = 'pulse-dot' + (ok ? '' : ' error');
    document.getElementById('api-label').textContent = ok ? 'API Connected' : 'API Error';
  } catch {
    document.getElementById('api-dot').className = 'pulse-dot error';
    document.getElementById('api-label').textContent = 'API Unreachable';
  }
}
checkApiHealth();
setInterval(checkApiHealth, 15000);

// ── Toast ──
let toastTimer = null;
function showToast(msg) {
  const t = document.getElementById('toast');
  t.textContent = msg;
  t.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => t.classList.remove('show'), 4500);
}

// ── Client-side threshold logic ──
let _lastScore = null;

function getThresholds() {
  const s = Math.max(0.01, Math.min(0.99, parseFloat(document.getElementById('thresh_suspicious').value) || 0.55));
  const f = Math.max(0.01, Math.min(0.99, parseFloat(document.getElementById('thresh_fraud').value)     || 0.75));
  // ensure suspicious < fraud; clamp if user entered bad combo
  return { suspicious: Math.min(s, f - 0.01), fraud: f };
}

function clientDecision(score) {
  const { suspicious, fraud } = getThresholds();
  if (score >= fraud)      return 'FRAUD';
  if (score >= suspicious) return 'SUSPICIOUS';
  return 'NORMAL';
}

function updatePreview() {
  const el  = document.getElementById('preview-result');
  if (_lastScore === null) {
    el.className = 'preview-val prev-idle';
    el.textContent = 'Aucun score encore';
    return;
  }
  const dec = clientDecision(_lastScore);
  const { suspicious, fraud } = getThresholds();
  const cls = dec === 'FRAUD' ? 'prev-fraud' : dec === 'SUSPICIOUS' ? 'prev-suspicious' : 'prev-normal';
  el.className = 'preview-val ' + cls;
  el.textContent = `Score ${_lastScore.toFixed(4)} → ${dec}  (S≥${suspicious.toFixed(2)} · F≥${fraud.toFixed(2)})`;
}

// ── SVG Gauge ──
const ARC_LEN = 201; // approximate arc length for the semicircle path

function setGauge(score) {
  const offset = ARC_LEN * (1 - score);
  const fill = document.getElementById('gauge-fill');
  fill.style.strokeDashoffset = offset;

  // Needle dot position on arc: angle from -180deg to 0deg
  const angle = Math.PI * (1 - score); // π → 0
  const cx = 80 - 64 * Math.cos(angle);
  const cy = 80 - 64 * Math.sin(angle);
  const dot = document.getElementById('gauge-dot');
  dot.setAttribute('cx', cx.toFixed(1));
  dot.setAttribute('cy', cy.toFixed(1));
  dot.setAttribute('opacity', '1');

  // Color the score number using client-side thresholds
  const num = document.getElementById('gauge-num');
  const _gd = clientDecision(score);
  num.style.color = _gd === 'FRAUD' ? '#EF4444' : _gd === 'SUSPICIOUS' ? '#F59E0B' : '#10B981';

  // Animate number
  animateNumber(num, score);
}

function animateNumber(el, target) {
  const start = parseFloat(el.dataset.current || '0');
  const duration = 700;
  const t0 = performance.now();
  function step(now) {
    const p = Math.min((now - t0) / duration, 1);
    const ease = 1 - Math.pow(1 - p, 3);
    const val = start + (target - start) * ease;
    el.textContent = val.toFixed(4);
    if (p < 1) requestAnimationFrame(step);
    else el.dataset.current = target;
  }
  requestAnimationFrame(step);
}

// ── Decision Banner ──
// `decision` is always the client-side value from clientDecision()
function setDecision(score, decision) {
  const card  = document.getElementById('decision-card');
  const icon  = document.getElementById('decision-icon');
  const title = document.getElementById('decision-title');
  const sub   = document.getElementById('decision-sub');
  card.className = 'decision-card';
  const { suspicious, fraud } = getThresholds();
  const pct = (score * 100).toFixed(1);

  if (decision === 'FRAUD') {
    card.classList.add('decision-fraud');
    icon.textContent  = '🚨';
    title.textContent = 'ALERT — Fraud Detected';
    sub.textContent   = `Score ${pct}% ≥ seuil FRAUD ${(fraud * 100).toFixed(0)}% · Action immédiate requise`;
  } else if (decision === 'SUSPICIOUS') {
    card.classList.add('decision-suspicious');
    icon.textContent  = '⚠️';
    title.textContent = 'WARNING — Suspicious Activity';
    sub.textContent   = `Score ${pct}% ≥ seuil SUSPICIOUS ${(suspicious * 100).toFixed(0)}% · Revue manuelle recommandée`;
  } else {
    card.classList.add('decision-normal');
    icon.textContent  = '✅';
    title.textContent = 'SAFE — No Fraud Detected';
    sub.textContent   = `Score ${pct}% · En dessous des seuils (S≥${(suspicious*100).toFixed(0)}% / F≥${(fraud*100).toFixed(0)}%)`;
  }
}

// ── Model Bars ──
function setModels(ms) {
  const models = { if: ms.isolation_forest ?? 0, ae: ms.autoencoder ?? 0, gnn: ms.gnn ?? 0 };
  [['if','pct-if','bar-if'], ['ae','pct-ae','bar-ae'], ['gnn','pct-gnn','bar-gnn']].forEach(([k, pid, bid]) => {
    const v = models[k]; const pct = (v * 100).toFixed(1) + '%';
    document.getElementById(bid).style.width = pct;
    animateNumber(document.getElementById(pid), v);
    document.getElementById(pid).textContent = pct;
  });
}

// ── Rules Badges ──
function setRules(rules) {
  const wrap = document.getElementById('rules-wrap');
  wrap.innerHTML = '';
  if (!rules || rules.length === 0) {
    wrap.innerHTML = '<span class="badge badge-safe">✓ No rules triggered</span>';
    return;
  }
  rules.forEach(r => {
    const lo = r.toLowerCase();
    let cls = 'badge-info';
    let icon = '⚡';
    if (lo.includes('irsf') || lo.includes('fraud') || lo.includes('spam') || lo.includes('sim') || lo.includes('stolen')) {
      cls = 'badge-fraud'; icon = '🚨';
    } else if (lo.includes('geo') || lo.includes('speed') || lo.includes('travel') || lo.includes('tower')) {
      cls = 'badge-geo'; icon = '📍';
    }
    const b = document.createElement('span');
    b.className = 'badge ' + cls;
    b.textContent = icon + ' ' + r;
    wrap.appendChild(b);
  });
}

// ── History ──
const _history = [];
// `decision` is the client-side value at time of scoring
function addHistory(ev, res, decision) {
  const score = res.fraud_score;
  _history.unshift({
    time:     new Date().toLocaleTimeString('en-GB', { hour12: false }),
    caller:   ev.caller_id,
    country:  ev.country_code || 'MA',
    type:     ev.call_type,
    duration: ev.call_duration_sec + 's',
    score,
    decision: decision,   // ← client-side threshold decision
    rules:    (res.triggered_rules || []).length,
    latency:  res.processing_time_ms != null ? res.processing_time_ms.toFixed(1) + ' ms' : '—',
  });
  if (_history.length > 10) _history.pop();
  renderHistory();
}

function renderHistory() {
  const tbody = document.getElementById('history-body');
  tbody.innerHTML = _history.map((e, i) => {
    const chipCls = e.decision === 'FRAUD' ? 'chip-fraud' : e.decision === 'SUSPICIOUS' ? 'chip-suspicious' : 'chip-normal';
    // bar colour derived from stored decision (respects threshold at time of scoring)
    const barColor = e.decision === 'FRAUD' ? '#EF4444' : e.decision === 'SUSPICIOUS' ? '#F59E0B' : '#10B981';
    return `<tr class="${i === 0 ? 'row-new' : ''}">
      <td class="mono">${e.time}</td>
      <td class="mono">${e.caller}</td>
      <td style="font-weight:600">${e.country}</td>
      <td>${e.type}</td>
      <td class="mono">${e.duration}</td>
      <td>
        <div class="tbl-score">
          <span class="tbl-score-num" style="color:${barColor}">${(e.score*100).toFixed(1)}%</span>
          <div class="mini-bar-wrap"><div class="mini-bar" style="width:${(e.score*100).toFixed(1)}%;background:${barColor}"></div></div>
        </div>
      </td>
      <td><span class="chip ${chipCls}">${e.decision}</span></td>
      <td style="color:var(--muted2)">${e.rules}</td>
      <td style="color:#60A5FA;font-size:11px">${e.latency}</td>
    </tr>`;
  }).join('');
}

// ── Submit ──
async function handleSubmit() {
  const btn = document.getElementById('submitBtn');
  const spinner = document.getElementById('spinner');

  btn.disabled = true;
  btn.classList.add('loading');
  spinner.style.display = 'block';

  const ev = {
    caller_id:         document.getElementById('caller_id').value.trim(),
    receiver_id:       document.getElementById('receiver_id').value.trim(),
    timestamp:         document.getElementById('timestamp').value + ':00',
    call_duration_sec: parseInt(document.getElementById('call_duration_sec').value, 10),
    call_type:         document.getElementById('call_type').value,
    cell_tower_id:     document.getElementById('cell_tower_id').value.trim(),
    country_code:      document.getElementById('country_code').value.trim() || 'MA',
    latitude:          parseFloat(document.getElementById('latitude').value),
    longitude:         parseFloat(document.getElementById('longitude').value),
    roaming_flag:      document.getElementById('roaming_flag').checked,
  };

  try {
    const resp = await fetch('/score/event', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(ev),
    });

    if (!resp.ok) {
      const txt = await resp.text();
      throw new Error(`HTTP ${resp.status} — ${txt.slice(0, 150)}`);
    }

    const res = await resp.json();
    const score = res.fraud_score;

    // ── client-side threshold decision (overrides server decision) ──
    _lastScore = score;
    const decision = clientDecision(score);
    updatePreview();

    setGauge(score);
    setDecision(score, decision);
    setModels(res.model_scores || {});
    setRules(res.triggered_rules || []);

    document.getElementById('meta-rid').textContent = res.request_id || '—';
    document.getElementById('meta-lat').textContent = res.processing_time_ms != null ? res.processing_time_ms.toFixed(2) + ' ms' : '—';
    document.getElementById('meta-time').textContent = new Date().toLocaleTimeString('en-GB', { hour12: false });

    addHistory(ev, res, decision);

  } catch (err) {
    showToast('Error: ' + err.message);
  } finally {
    btn.disabled = false;
    btn.classList.remove('loading');
    spinner.style.display = 'none';
  }
}

// ── Presets ──
function loadPreset(name) {
  const now = new Date(); now.setSeconds(0, 0);
  const ts = now.toISOString().slice(0, 16);
  const set = (id, v) => { document.getElementById(id).value = v; };
  const setCheck = (id, v) => {
    document.getElementById(id).checked = v;
    document.getElementById('roaming-lbl').textContent = v ? 'Roaming' : 'Domestic';
  };
  const setSelect = (id, v) => {
    const el = document.getElementById(id);
    [...el.options].forEach((o, i) => { if (o.value === v) el.selectedIndex = i; });
  };

  if (name === 'normal') {
    set('caller_id', '+212612345678'); set('receiver_id', '+212712345679');
    set('timestamp', ts); set('call_duration_sec', 120);
    setSelect('call_type', 'VOICE');
    set('cell_tower_id', 'TOWER_001'); set('country_code', 'MA');
    set('latitude', 33.5731); set('longitude', -7.5898); setCheck('roaming_flag', false);
  } else if (name === 'irsf') {
    set('caller_id', '+212612999001'); set('receiver_id', '+22412000001');
    set('timestamp', ts); set('call_duration_sec', 3600);
    setSelect('call_type', 'VOICE');
    set('cell_tower_id', 'TOWER_017'); set('country_code', 'GN');
    set('latitude', 9.5370); set('longitude', -13.6773); setCheck('roaming_flag', true);
  } else if (name === 'sim') {
    set('caller_id', '+212612777777'); set('receiver_id', '+33612345678');
    set('timestamp', ts); set('call_duration_sec', 30);
    setSelect('call_type', 'VOICE');
    set('cell_tower_id', 'TOWER_020'); set('country_code', 'FR');
    set('latitude', 48.8566); set('longitude', 2.3522); setCheck('roaming_flag', true);
  }
}

// ── Enter key submits ──
document.querySelectorAll('.form-input').forEach(el => {
  el.addEventListener('keydown', e => { if (e.key === 'Enter') handleSubmit(); });
});

// ── Auto-refresh every 30s (re-score last event) ──
let _lastEvent = null;
const _origSubmit = handleSubmit;
// wrap to capture last event
(function() {
  let refreshTimer = null;
  let countdownVal = 30;
  setInterval(() => {
    countdownVal--;
    if (countdownVal <= 0) { countdownVal = 30; if (_lastEvent) handleSubmit(); }
  }, 1000);
})();
</script>
</body>
</html>"""


@router.get("/dashboard", response_class=HTMLResponse, tags=["Dashboard"])
async def get_dashboard() -> HTMLResponse:
    """Serve the TelecomGuard fraud detection dashboard."""
    return HTMLResponse(content=_HTML)
