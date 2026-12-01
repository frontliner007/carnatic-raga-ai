"""
Carnatic Raga AI - Local Interactive Web Testing Application.
Zero external server dependencies (uses Python built-in http.server + JSON API).
Supports:
- Direct in-browser microphone singing recording & instant raga identification.
- Audio file drag-and-drop analysis.
- Visual Swarasthana pitch distribution chart.
- Demo sample auditioning (Mohanam, Kalyani, Hamsadhwani, etc.).
- Integrated Tanpura drone audio.
"""

import os
import sys
import json
import io
import tempfile
from urllib.parse import urlparse, parse_qs
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
import soundfile as sf
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from carnatic_ai.theory import RAGA_DATABASE, SEMITONE_TO_SWARA, SWARASTHANA_CENTS, get_raga
from carnatic_ai.pitch import (
    load_audio_and_track_pitch,
    SHRUTI_FREQUENCIES,
    yin_pitch_track,
    fold_cents_to_octave,
    estimate_tonic,
    extract_pitch_candidates,
    hz_to_cents,
)
from carnatic_ai.identifier import RagaIdentifier
from carnatic_ai.tanpura import generate_tanpura_cycle


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Carnatic Raga AI - Interactive Raga Identifier</title>
<style>
  :root {
    --bg: #0f172a;
    --card: #1e293b;
    --accent: #f59e0b;
    --accent-hover: #d97706;
    --text: #f8fafc;
    --muted: #94a3b8;
    --border: #334155;
    --green: #10b981;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }
  body { background: var(--bg); color: var(--text); padding: 24px; min-height: 100vh; }
  .container { max-width: 900px; margin: 0 auto; }
  header { text-align: center; margin-bottom: 28px; }
  h1 { font-size: 2rem; color: var(--accent); margin-bottom: 8px; font-weight: 700; letter-spacing: -0.5px; }
  p.subtitle { color: var(--muted); font-size: 1rem; }
  
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 20px; margin-bottom: 24px; }
  @media(max-width: 768px) { .grid { grid-template-columns: 1fr; } }
  
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 20px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.2); min-width: 0; overflow: hidden; }
  .card h2 { font-size: 1.15rem; margin-bottom: 14px; color: var(--text); display: flex; align-items: center; gap: 8px; }
  
  button {
    background: var(--accent); color: #000; font-weight: 600; border: none; padding: 12px 20px;
    border-radius: 8px; cursor: pointer; font-size: 0.95rem; transition: background 0.2s, transform 0.1s;
    display: inline-flex; align-items: center; justify-content: center; gap: 8px; width: 100%;
  }
  button:hover { background: var(--accent-hover); }
  button:active { transform: scale(0.98); }
  button.recording { background: #ef4444; color: #fff; animation: pulse 1.5s infinite; }
  @keyframes pulse { 0%, 100% { opacity: 1; } 50% { opacity: 0.6; } }

  .btn-secondary { background: #334155; color: var(--text); margin-top: 10px; }
  .btn-secondary:hover { background: #475569; }

  .shruti-select { display: flex; align-items: center; gap: 10px; margin-bottom: 14px; }
  select, input[type="file"] {
    background: #0f172a; border: 1px solid var(--border); color: var(--text);
    padding: 8px 12px; border-radius: 6px; font-size: 0.9rem; flex: 1;
  }
  
  .status-box { margin-top: 14px; padding: 12px; border-radius: 6px; background: #0f172a; font-size: 0.88rem; color: var(--muted); border-left: 3px solid var(--accent); min-height: 48px; }
  
  .sample-btns { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
  .sample-badge {
    background: #334155; padding: 6px 12px; border-radius: 6px; font-size: 0.82rem; cursor: pointer;
    transition: 0.2s; user-select: none;
  }
  .sample-badge:hover { background: var(--accent); color: #000; font-weight: 600; }

  /* Results Card */
  .results-container { display: none; margin-top: 24px; }
  .winner-banner {
    background: linear-gradient(135deg, rgba(245,158,11,0.15), rgba(16,185,129,0.15));
    border: 1px solid var(--accent); border-radius: 10px; padding: 18px; margin-bottom: 20px;
  }
  .winner-title { font-size: 1.6rem; color: var(--accent); font-weight: 700; }
  .winner-conf { font-size: 1.1rem; color: var(--green); font-weight: 600; margin-left: 8px; }
  .tags { display: flex; gap: 6px; flex-wrap: wrap; margin-top: 8px; }
  .tag { background: #0f172a; border: 1px solid var(--border); padding: 4px 10px; border-radius: 20px; font-size: 0.8rem; }
  
  .chart-row { display: flex; align-items: center; margin-bottom: 6px; font-size: 0.85rem; }
  .chart-label { width: 140px; color: var(--muted); }
  .chart-bar-wrap { flex: 1; background: #0f172a; height: 18px; border-radius: 4px; overflow: hidden; margin: 0 10px; }
  .chart-bar { height: 100%; background: var(--accent); border-radius: 4px; width: 0%; transition: width 0.6s cubic-bezier(0.4, 0, 0.2, 1); }
  .chart-bar.active-swara { background: var(--green); }
  .chart-val { width: 50px; text-align: right; color: var(--muted); font-size: 0.8rem; }
  
  .prayogas-list { margin-top: 12px; list-style: none; font-size: 0.88rem; }
  .prayogas-list li { background: #0f172a; padding: 6px 10px; border-radius: 4px; margin-bottom: 4px; border-left: 3px solid var(--green); }
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>Carnatic Raga AI</h1>
    <p class="subtitle">Listen to user singing • Real-time pitch tracking • Indian Classical Raga Recognition</p>
  </header>

  <div class="grid">
    <!-- Mic Input Card -->
    <div class="card">
      <h2>🎤 Live Microphone Singing</h2>
      <div class="shruti-select">
        <label for="shruti">Shruti / Tonic:</label>
        <select id="shruti">
          <option value="auto" selected>Auto-Detect (Sing Sa–Pa–Sa first to auto-lock!)</option>
          <option value="C3">C3 (130.8 Hz - 1 katte)</option>
          <option value="C#3">C#3 (138.6 Hz - 1.5 katte)</option>
          <option value="D3">D3 (146.8 Hz - 2 katte / Male Standard)</option>
          <option value="D#3">D#3 (155.6 Hz - 2.5 katte)</option>
          <option value="G3">G3 (196.0 Hz - 5 katte)</option>
          <option value="C4">C4 (261.6 Hz - Female Standard)</option>
        </select>
      </div>

      <div style="margin-bottom:14px; display:flex; align-items:center; gap:8px; flex-wrap:wrap;">
        <button id="radelBtn" onclick="toggleRadelShruti()" type="button" style="flex:1; background:#334155; color:#f8fafc; font-size:0.84rem; padding:8px 12px; border:1px solid var(--border);">
          <span>📻</span> <span id="radelText">Sruthi Box (Sa–Pa–Sa')</span>
        </button>
      </div>
      <div id="lockedShrutiBanner" style="display:none; margin-bottom:12px; padding:7px 10px; background:#065f4633; border:1px solid #10b981; border-radius:6px; font-size:0.83rem; color:#6ee7b7; justify-content:space-between; align-items:center; gap:8px;">
        <span id="lockedShrutiLabel">🔒 Locked Shruti</span>
        <button onclick="clearLockedShruti()" type="button" style="width:auto; padding:3px 9px; font-size:0.76rem; background:#1e293b; color:#fde68a; border:1px solid #f59e0b66; border-radius:5px; cursor:pointer;">🔄 Change Shruti</button>
      </div>

      <div class="shruti-select" style="margin-bottom:10px;">
        <label for="recDuration">Duration Mode:</label>
        <select id="recDuration">
          <option value="manual" selected>Manual Stop (Sing as long as you want!)</option>
          <option value="15">15 Seconds</option>
          <option value="25">25 Seconds</option>
          <option value="40">40 Seconds</option>
          <option value="60">60 Seconds</option>
        </select>
      </div>

      <div id="saPaSaTip" style="margin-bottom:10px; padding:8px 12px; background:#1e293b; border:1px solid #f59e0b66; border-radius:8px; font-size:0.82rem; color:#fde68a; line-height:1.4;">
        🎯 <strong>Tip:</strong> Start by singing <strong>Sa – Pa – Sa – Pa – Sa</strong> (~3.5s) — we'll auto-lock your Shruti, pick up the Sruthi Box on your pitch, and track your raga!
      </div>

      <div style="display:flex; gap:10px; align-items:stretch;">
        <button id="micBtn" onclick="toggleRecording()" style="flex:2;">
          <span id="micIcon">🎙️</span> <span id="micText">Start Singing</span>
        </button>
        <label for="fileInput" style="flex:1; display:inline-flex; align-items:center; justify-content:center; gap:6px; background:#334155; color:#f8fafc; font-weight:600; font-size:0.9rem; border-radius:8px; cursor:pointer; border:1px solid var(--border); padding:0 10px;">
          <span>📂</span> <span>Upload</span>
        </label>
        <input type="file" id="fileInput" accept=".wav,.mp3,.flac,.aac,.m4a" onchange="uploadAudioFile()" style="display:none;">
      </div>

      <button id="hwMicBtn" onclick="startHardwareRecording()" class="btn-secondary" style="margin-top:10px;">
        <span>💻</span> <span>Record via System Mic (Direct Hardware)</span>
      </button>

      <div style="background:#0f172a; height:6px; border-radius:3px; overflow:hidden; margin-top:8px;">
        <div id="vuBar" style="height:100%; width:0%; background:#10b981; transition:width 0.05s ease;"></div>
      </div>

      <div class="status-box" id="micStatus">
        Ready. Press <b>Start Singing</b> or <b>Upload</b> an audio file.
      </div>
      <div id="liveNotePanel" style="display:none; margin-top:10px; background:#0f172a; border:1px solid var(--accent); border-radius:8px; padding:10px 12px;">
        <div style="display:flex; align-items:center; justify-content:space-between; gap:10px;">
          <div style="display:flex; align-items:center; gap:10px;">
            <span id="liveSwaraBadge" style="font-size:1.4rem; font-weight:800; color:#f59e0b; background:#f59e0b22; padding:4px 12px; border-radius:8px; min-width:52px; text-align:center;">--</span>
            <div>
              <div id="liveHzText" style="font-size:0.85rem; color:var(--text); font-weight:600;">Listening...</div>
              <div id="liveThinkText" style="font-size:0.78rem; color:var(--muted);">Waiting for first notes...</div>
            </div>
          </div>
          <span style="font-size:0.75rem; color:#10b981; font-weight:600;">● LIVE</span>
        </div>
        <div id="liveSwaraRibbon" style="margin-top:8px; font-size:0.82rem; color:#38bdf8; white-space:normal; line-height:1.4; max-height:46px; overflow-y:auto;"></div>
      </div>
      <div class="status-box" id="liveFeedBox" style="display:none; margin-top:8px; border-color:var(--accent); max-height:140px; overflow-y:auto;"></div>
    </div>

    <!-- Live 12-Note Swara Bar Graph Card -->
    <div class="card">
      <h2>📊 Live Swara Placement (12 Notes)</h2>
      <p style="font-size:0.84rem; color:var(--muted); margin-bottom:12px;">
        Real-time pitch distribution across all 12 swarasthanas as you sing:
      </p>
      <div id="liveTopSwaraChart"></div>
      <div id="liveRagaSummaryBox" style="margin-top:14px; padding:12px 14px; background:#0f172a; border:1px solid var(--border); border-radius:8px;">
        <div style="font-size:0.75rem; text-transform:uppercase; letter-spacing:0.8px; color:var(--muted); margin-bottom:4px;">Current Raga Estimate</div>
        <div id="liveRagaSummaryTitle" style="font-size:1.15rem; font-weight:700; color:#f8fafc;">Waiting for singing...</div>
        <div id="liveRagaSummarySub" style="font-size:0.82rem; color:var(--muted); margin-top:3px;">Sing Sa–Pa–Sa–Pa–Sa first, then your raga phrases.</div>
      </div>
    </div>
  </div>

  <!-- Results Section -->
  <div class="card results-container" id="resultsSection">
    <div class="winner-banner">
      <div style="display:flex; align-items:baseline; justify-content:space-between;">
        <div>
          <span style="font-size:0.85rem; text-transform:uppercase; color:var(--muted); letter-spacing:1px;">Identified Raga</span>
          <div class="winner-title" id="winnerName">MOHANAM</div>
        </div>
        <div class="winner-conf" id="winnerConf">100% Match</div>
      </div>
      <p id="winnerDesc" style="font-size:0.9rem; color:var(--muted); margin-top:6px;"></p>
      <div class="tags" id="winnerTags"></div>
    </div>

    <!-- Raga Flip Timeline -->
    <div style="margin-top:16px; margin-bottom:18px;" id="timelineBox">
      <h3 style="font-size:1rem; margin-bottom:8px; color:var(--text);">Real-Time Raga Progression & Flip Timeline</h3>
      <div id="timelineList" style="display:flex; flex-direction:column; gap:6px; font-size:0.86rem;"></div>
    </div>

    <!-- Swarasthana Distribution -->
    <h3 style="font-size:1rem; margin-bottom:12px; color:var(--text);">Swarasthana Vocal Pitch Distribution (PCD)</h3>
    <div id="swaraChart"></div>

    <div style="margin-top:16px;" id="prayogaBox">
      <h3 style="font-size:1rem; margin-bottom:8px; color:var(--text);">Signature Phrases Heard (Prayogas)</h3>
      <ul class="prayogas-list" id="prayogaList"></ul>
    </div>

    <div style="margin-top:20px;">
      <h3 style="font-size:1rem; margin-bottom:10px; color:var(--text);">Top Ranked Candidates</h3>
      <table style="width:100%; border-collapse:collapse; font-size:0.88rem; color:var(--muted);">
        <thead>
          <tr style="border-bottom:1px solid var(--border); text-align:left;">
            <th style="padding:6px;">Rank</th>
            <th style="padding:6px;">Raga</th>
            <th style="padding:6px;">Confidence</th>
            <th style="padding:6px;">Combo Match (PCDD)</th>
            <th style="padding:6px;">PCD Match</th>
            <th style="padding:6px;">Scale Consistency</th>
          </tr>
        </thead>
        <tbody id="candidateTable"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
let isRecording = false;
let currentStream = null;
let currentInput = null;
let currentRecorderNode = null;
let currentPcmBuffers = [];
let recordingTimer = null;
let livePollTimer = null;
let liveInFlight = false;
let liveHistory = [];
let liveNoteStream = [];
let liveSwaraCounts = new Array(12).fill(0);
let liveActiveIdx = -1;
let liveTonicHz = 146.83;
let lockedTonicHz = null;
let elapsedSeconds = 0;

function buildIdentifyUrl(shruti, isLive) {
  let url = `/api/identify?shruti=${encodeURIComponent(shruti)}`;
  if (lockedTonicHz) url += `&tonic_hz=${lockedTonicHz.toFixed(2)}`;
  if (isLive) url += "&live=1";
  return url;
}

function clearLockedShruti() {
  lockedTonicHz = null;
  const banner = document.getElementById("lockedShrutiBanner");
  if (banner) banner.style.display = "none";
  const status = document.getElementById("micStatus");
  if (status && !isRecording) {
    status.innerHTML = "🔓 <b>Shruti unlocked.</b> Next recording will re-lock from <b>Sa–Pa–Sa–Pa–Sa</b> (or pick a Shruti above).";
  }
}

async function lockShrutiSaPaSa() {
  if (isRecording) return;
  const btn = document.getElementById("lockShrutiBtn");
  const txt = document.getElementById("lockShrutiText");
  const status = document.getElementById("micStatus");
  try {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false }
    });
    const ctx = new (window.AudioContext || window.webkitAudioContext)();
    if (ctx.state === "suspended") await ctx.resume();
    const src = ctx.createMediaStreamSource(stream);
    const node = ctx.createScriptProcessor(4096, 1, 1);
    const zero = ctx.createGain();
    zero.gain.value = 0.0;
    const bufs = [];
    node.onaudioprocess = (e) => {
      const ch = e.inputBuffer.getChannelData(0);
      bufs.push(new Float32Array(ch));
      let s = 0;
      for (let i = 0; i < ch.length; i += 4) s += ch[i] * ch[i];
      const vu = document.getElementById("vuBar");
      if (vu) vu.style.width = Math.min(100, Math.round(Math.sqrt(s / (ch.length / 4)) * 400)) + "%";
    };
    src.connect(node); node.connect(zero); zero.connect(ctx.destination);

    let secLeft = 4;
    btn.disabled = true;
    txt.innerText = `Sing Sa–Pa–Sa... (${secLeft}s)`;
    status.innerHTML = "🎯 <b>Calibration:</b> Sing <b>Sa - Pa - Sa - Pa - Sa</b> steadily for 4 seconds...";
    const cd = setInterval(() => {
      secLeft--;
      if (secLeft > 0) txt.innerText = `Sing Sa–Pa–Sa... (${secLeft}s)`;
    }, 1000);

    setTimeout(async () => {
      clearInterval(cd);
      node.disconnect(); src.disconnect(); stream.getTracks().forEach(t => t.stop());
      const tot = bufs.reduce((a, b) => a + b.length, 0);
      const merged = new Float32Array(tot);
      let off = 0;
      for (const b of bufs) { merged.set(b, off); off += b.length; }
      const wavBlob = encodeWAV(merged, ctx.sampleRate);
      await ctx.close();

      txt.innerText = "Locking Shruti...";
      const res = await fetch("/api/lock_shruti", { method: "POST", body: wavBlob });
      const data = await res.json();
      btn.disabled = false;
      if (data && data.tonic_hz) {
        lockedTonicHz = data.tonic_hz;
        liveTonicHz = data.tonic_hz;
        const notes = ["C","C#","D","D#","E","F","F#","G","G#","A","A#","B"];
        const midi = Math.round(69 + 12 * Math.log2(data.tonic_hz / 440));
        const noteLbl = notes[((midi % 12) + 12) % 12] + (Math.floor(midi / 12) - 1);
        document.getElementById("lockedShrutiBanner").style.display = "flex";
        document.getElementById("lockedShrutiLabel").innerHTML =
          `🔒 Locked <b>Sa = ${data.tonic_hz.toFixed(1)} Hz (${noteLbl})</b> • Pa = ${data.pa_hz.toFixed(1)} Hz`;
        txt.innerText = `Re-lock Shruti (${noteLbl})`;
        status.innerHTML = `✅ Shruti locked to <b>${data.tonic_hz.toFixed(1)} Hz (${noteLbl})</b>! Now press <b>Start Singing</b>.`;
      } else {
        txt.innerText = "Lock Shruti (Sing Sa–Pa–Sa)";
        status.innerHTML = "Could not detect steady Sa–Pa–Sa. Please try again closer to the mic.";
      }
    }, 4200);
  } catch (e) {
    btn.disabled = false;
    txt.innerText = "Lock Shruti (Sing Sa–Pa–Sa)";
    status.innerHTML = "Mic calibration error: " + e.message;
  }
}

function renderTopLiveBars(energies, currentIdx = -1, activeSet = null) {
  const el = document.getElementById("liveTopSwaraChart");
  if (!el) return;
  const maxE = Math.max(...energies, 0.01);
  const labels = ["S","R1","R2","G2","G3","M1","M2","P","D1","D2","N2","N3"];
  el.innerHTML = energies.map((e, idx) => {
    const pct = Math.min(100, Math.round((e / maxE) * 100));
    const isNow = idx === currentIdx;
    const isDetected = activeSet ? activeSet.includes(labels[idx]) : (e > 0.04);
    const barColor = isNow ? "#f59e0b" : (isDetected ? "#10b981" : "#3b82f6");
    return `
      <div class="chart-row" style="margin-bottom:5px;">
        <div class="chart-label" style="width:42px; color:${isNow ? '#f59e0b' : 'var(--muted)'}; font-weight:${isNow ? '800' : '400'};">${labels[idx]}</div>
        <div class="chart-bar-wrap" style="height:12px;">
          <div class="chart-bar" style="width:${pct}%; background:${barColor}; transition:width 0.12s ease;"></div>
        </div>
        <div class="chart-val" style="width:44px;">${(e * 100).toFixed(0)}%</div>
      </div>
    `;
  }).join("");
}
document.addEventListener("DOMContentLoaded", () => renderTopLiveBars(new Array(12).fill(0)));

const SHRUTI_HZ_MAP = {
  "auto": 146.83, "C3": 130.81, "C#3": 138.59, "D3": 146.83, "D#3": 155.56,
  "E3": 164.81, "F3": 174.61, "F#3": 185.00, "G3": 196.00, "G#3": 207.65,
  "A3": 220.00, "A#3": 233.08, "B3": 246.94
};
const SWARA_NAMES_12 = ["S","R1","R2","G2","G3","M1","M2","P","D1","D2","N2","N3"];

function detectLivePitchJS(buf, sampleRate) {
  let rms = 0;
  for (let i = 0; i < buf.length; i++) rms += buf[i] * buf[i];
  rms = Math.sqrt(rms / buf.length);
  if (rms < 0.012) return null;

  const minLag = Math.floor(sampleRate / 1100);
  const maxLag = Math.min(Math.floor(buf.length / 2), Math.floor(sampleRate / 75));
  let bestLag = -1, bestCorr = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let num = 0, den1 = 0, den2 = 0;
    for (let i = 0; i < buf.length - lag; i += 2) {
      num += buf[i] * buf[i + lag];
      den1 += buf[i] * buf[i];
      den2 += buf[i + lag] * buf[i + lag];
    }
    const corr = num / (Math.sqrt(den1 * den2) + 1e-9);
    if (corr > bestCorr) { bestCorr = corr; bestLag = lag; }
  }
  if (bestCorr < 0.72 || bestLag <= 0) return null;
  return sampleRate / bestLag;
}
let audioContext = null;

const swaraLabels = [
  "S (Shadjam)", "R1 (Shuddha Ri)", "R2 (Chatushruti Ri)", "G2 (Sadharana Ga)",
  "G3 (Antara Ga)", "M1 (Shuddha Ma)", "M2 (Prati Ma)", "P (Panchamam)",
  "D1 (Shuddha Dha)", "D2 (Chatushruti Dha)", "N2 (Kaisiki Ni)", "N3 (Kakali Ni)"
];

let radelCtx = null;
let radelNodes = [];
let radelGain = null;
let radelOn = false;

function getActiveShrutiHz() {
  const shruti = document.getElementById("shruti").value;
  return lockedTonicHz || SHRUTI_HZ_MAP[shruti] || 146.83;
}

function updateRadelShrutiFreq(hz) {
  if (!radelOn || !radelCtx || radelNodes.length === 0) return;
  const baseHz = hz || getActiveShrutiHz();
  const ratios = [1.0, 1.0018, 1.5, 2.0];
  const now = radelCtx.currentTime;
  radelNodes.forEach((osc, i) => {
    osc.frequency.setTargetAtTime(baseHz * ratios[i], now, 0.05);
  });
  const text = document.getElementById("radelText");
  if (text) text.innerText = `📻 Sruthi Box ON (${baseHz.toFixed(1)} Hz Sa–Pa–Sa') — Click to Stop`;
}

function toggleRadelShruti() {
  const btn = document.getElementById("radelBtn");
  const text = document.getElementById("radelText");
  const baseHz = getActiveShrutiHz();

  if (!radelOn) {
    if (!radelCtx) {
      radelCtx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (radelCtx.state === "suspended") radelCtx.resume();

    const filter = radelCtx.createBiquadFilter();
    filter.type = "lowpass";
    filter.frequency.value = 950;
    filter.Q.value = 0.7;

    radelGain = radelCtx.createGain();
    radelGain.gain.setValueAtTime(0.001, radelCtx.currentTime);
    radelGain.gain.exponentialRampToValueAtTime(0.11, radelCtx.currentTime + 0.15);

    filter.connect(radelGain);
    radelGain.connect(radelCtx.destination);

    // Classic Radel electronic shruti box voices: Sa, detuned Sa (warmth), Pa (3/2), upper Sa' (2x)
    const voiceSpecs = [
      { ratio: 1.0, type: "sawtooth", vol: 0.42 },
      { ratio: 1.0018, type: "triangle", vol: 0.35 },
      { ratio: 1.5, type: "sawtooth", vol: 0.32 },
      { ratio: 2.0, type: "triangle", vol: 0.25 },
    ];
    radelNodes = voiceSpecs.map(spec => {
      const osc = radelCtx.createOscillator();
      const vGain = radelCtx.createGain();
      osc.type = spec.type;
      osc.frequency.value = baseHz * spec.ratio;
      vGain.gain.value = spec.vol;
      osc.connect(vGain);
      vGain.connect(filter);
      osc.start();
      return osc;
    });

    radelOn = true;
    btn.style.background = "#059669";
    btn.style.borderColor = "#10b981";
    text.innerText = `📻 Sruthi Box ON (${baseHz.toFixed(1)} Hz Sa–Pa–Sa') — Click to Stop`;
  } else {
    radelNodes.forEach(osc => { try { osc.stop(); osc.disconnect(); } catch (e) {} });
    radelNodes = [];
    if (radelGain) { try { radelGain.disconnect(); } catch (e) {} radelGain = null; }
    radelOn = false;
    btn.style.background = "#334155";
    btn.style.borderColor = "var(--border)";
    text.innerText = "Sruthi Box (Sa–Pa–Sa')";
  }
}

document.addEventListener("DOMContentLoaded", () => {
  const shrutiSel = document.getElementById("shruti");
  if (shrutiSel) {
    shrutiSel.addEventListener("change", () => {
      if (lockedTonicHz) clearLockedShruti();
      if (radelOn) updateRadelShrutiFreq();
    });
  }
});

async function startHardwareRecording() {
  const btn = document.getElementById("hwMicBtn");
  const status = document.getElementById("micStatus");
  const shruti = document.getElementById("shruti").value;
  const durationMode = document.getElementById("recDuration").value;
  const duration = durationMode === "manual" ? 12 : parseInt(durationMode);

  btn.disabled = true;
  for (let c = 3; c >= 1; c--) {
    status.innerHTML = `Get ready to sing... <b>${c}</b>...`;
    btn.innerHTML = `<span>⏳</span> <span>Starting in ${c}...</span>`;
    await new Promise(r => setTimeout(r, 900));
  }

  btn.className = "btn-secondary recording";
  btn.innerHTML = `<span>🔴</span> <span>Recording via Hardware Mic (${duration}s)...</span>`;
  status.innerHTML = `🔴 <b>Recording active via Computer Microphone!</b> Sing your phrase now... (${duration}s)`;

  try {
    const res = await fetch(`/api/record_hardware?duration=${duration}&shruti=${encodeURIComponent(shruti)}`);
    const data = await res.json();
    renderResults(data);
    status.innerHTML = `Identified: <b>${data.top.raga_name}</b> (${Math.round(data.top.confidence * 100)}% confidence)`;
  } catch(e) {
    status.innerHTML = `Error recording hardware mic: ${e.message}`;
  } finally {
    btn.disabled = false;
    btn.className = "btn-secondary";
    btn.innerHTML = `<span>💻</span> <span>Record via System Mic (Direct Hardware)</span>`;
  }
}

let autoLockAttempted = false;
let melodyStartSample = 0;

async function toggleRecording() {
  if (isRecording) {
    stopRecording();
  } else {
    startRecording();
  }
}

async function startRecording() {
  const btn = document.getElementById("micBtn");
  const status = document.getElementById("micStatus");
  const shruti = document.getElementById("shruti").value;
  const durationMode = document.getElementById("recDuration").value;

  try {
    currentStream = await navigator.mediaDevices.getUserMedia({
      audio: {
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      }
    });
    audioContext = new (window.AudioContext || window.webkitAudioContext)();
    if (audioContext.state === 'suspended') {
      await audioContext.resume();
    }
    
    isRecording = true;
    currentPcmBuffers = [];
    elapsedSeconds = 0;
    liveHistory = [];
    liveNoteStream = [];
    liveSwaraCounts = new Array(12).fill(0);
    liveActiveIdx = -1;
    renderTopLiveBars(liveSwaraCounts);
    liveTonicHz = lockedTonicHz || SHRUTI_HZ_MAP[shruti] || 146.83;
    liveInFlight = false;
    autoLockAttempted = false;
    melodyStartSample = 0;
    const livePanel = document.getElementById("liveNotePanel");
    if (livePanel) {
      livePanel.style.display = "block";
      document.getElementById("liveSwaraBadge").innerText = "--";
      document.getElementById("liveHzText").innerText = "Listening...";
      document.getElementById("liveThinkText").innerText = (!lockedTonicHz && shruti === "auto")
        ? "🎯 Sing Sa – Pa – Sa – Pa – Sa (~3.5s) to auto-lock Shruti..."
        : "Tracking notes from second 1...";
      document.getElementById("liveSwaraRibbon").innerText = "";
    }
    const liveBox = document.getElementById("liveFeedBox");
    if (liveBox) {
      liveBox.style.display = "block";
      liveBox.innerHTML = "⏱️ <b>Live Raga Tracker:</b> Listening for first notes...";
    }
    const resSec = document.getElementById("resultsSection");
    if (resSec) resSec.style.display = "none";
    const sumTitle = document.getElementById("liveRagaSummaryTitle");
    const sumSub = document.getElementById("liveRagaSummarySub");
    if (sumTitle) sumTitle.innerText = "🎯 Locking Shruti (Sa–Pa–Sa)...";
    if (sumSub) sumSub.innerText = "Sing Sa–Pa–Sa–Pa–Sa (~3.5s) first, then continue into your raga.";

    btn.className = "recording";
    btn.innerHTML = `<span id="micIcon">⏹️</span> <span>Stop Singing & Identify (0s)</span>`;
    status.innerHTML = (!lockedTonicHz && shruti === "auto")
      ? `🎯 <b>Step 1 (first ~3.5s):</b> Sing <b>Sa – Pa – Sa – Pa – Sa</b> to auto-lock your Shruti, then continue into your raga!`
      : `🔴 <b>Recording active...</b> Sing your phrase or alapana now. Click "Stop" when done!`;

    currentInput = audioContext.createMediaStreamSource(currentStream);
    const bufferSize = 4096;
    currentRecorderNode = audioContext.createScriptProcessor(bufferSize, 1, 1);
    
    currentRecorderNode.onaudioprocess = (e) => {
      if (!isRecording) return;
      const channel = e.inputBuffer.getChannelData(0);
      currentPcmBuffers.push(new Float32Array(channel));

      // Live Audio VU meter
      let sumSq = 0;
      for (let j = 0; j < channel.length; j += 4) {
        sumSq += channel[j] * channel[j];
      }
      let rms = Math.sqrt(sumSq / (channel.length / 4));
      let vuBar = document.getElementById("vuBar");
      if (vuBar) {
        let widthPct = Math.min(100, Math.round(rms * 400));
        vuBar.style.width = widthPct + "%";
      }

      // Real-time client-side note visualization (~11x/sec from second 0)
      const f0 = detectLivePitchJS(channel, audioContext.sampleRate);
      if (f0) {
        const cents = ((1200 * Math.log2(f0 / liveTonicHz)) % 1200 + 1200) % 1200;
        const st = Math.round(cents / 100) % 12;
        const swName = SWARA_NAMES_12[st];
        const badge = document.getElementById("liveSwaraBadge");
        const hzEl = document.getElementById("liveHzText");
        if (badge) badge.innerText = swName;
        if (hzEl) hzEl.innerText = `${f0.toFixed(1)} Hz (ref S=${liveTonicHz.toFixed(1)} Hz)`;
        liveSwaraCounts[st] += 1;
        liveActiveIdx = st;
        const totHits = liveSwaraCounts.reduce((a, b) => a + b, 0) || 1;
        renderTopLiveBars(liveSwaraCounts.map(c => c / totHits), st);
        if (liveNoteStream.length === 0 || liveNoteStream[liveNoteStream.length - 1] !== swName) {
          liveNoteStream.push(swName);
          if (liveNoteStream.length > 24) liveNoteStream.shift();
          const rib = document.getElementById("liveSwaraRibbon");
          if (rib) rib.innerText = "Notes: " + liveNoteStream.join(" → ");
        }
      }
    };

    // Use zero-gain node to prevent browser speaker feedback suppression from muting mic
    const zeroGain = audioContext.createGain();
    zeroGain.gain.value = 0.0;
    currentInput.connect(currentRecorderNode);
    currentRecorderNode.connect(zeroGain);
    zeroGain.connect(audioContext.destination);

    // Live Timer
    const maxSec = durationMode === "manual" ? 90 : parseInt(durationMode);
    recordingTimer = setInterval(() => {
      elapsedSeconds++;
      if (btn) {
        btn.innerHTML = `<span id="micIcon">⏹️</span> <span>Stop Singing & Identify (${elapsedSeconds}s)</span>`;
      }
      if (elapsedSeconds >= maxSec) {
        stopRecording();
      }
    }, 1000);

    // Live Real-Time Raga Polling (starts at 1.0s, updates every 1.2s)
    async function pollLiveRaga() {
      if (!isRecording || liveInFlight || currentPcmBuffers.length === 0) return;
      liveInFlight = true;
      try {
        const snapshot = currentPcmBuffers.slice();
        const totalLen = snapshot.reduce((acc, b) => acc + b.length, 0);
        if (totalLen < audioContext.sampleRate * 0.8) {
          liveInFlight = false;
          return;
        }
        const merged = new Float32Array(totalLen);
        let off = 0;
        for (const b of snapshot) { merged.set(b, off); off += b.length; }

        // Auto-lock Shruti from initial Sa - Pa - Sa - Pa - Sa (~3.5s) when in Auto Shruti mode
        if (!lockedTonicHz && shruti === "auto" && !autoLockAttempted) {
          if (totalLen < audioContext.sampleRate * 3.5) {
            const thinkEl = document.getElementById("liveThinkText");
            if (thinkEl) thinkEl.innerText = "🎯 Sing Sa – Pa – Sa – Pa – Sa (~3.5s) to auto-lock Shruti...";
            liveInFlight = false;
            return;
          }
          autoLockAttempted = true;
          const lockBlob = encodeWav(merged, audioContext.sampleRate);
          const lockRes = await fetch("/api/lock_shruti", { method: "POST", body: lockBlob });
          const lockData = await lockRes.json();
          if (lockData && lockData.tonic_hz) {
            lockedTonicHz = lockData.tonic_hz;
            liveTonicHz = lockData.tonic_hz;
            melodyStartSample = totalLen;
            liveHistory = [];
            liveNoteStream = [];
            liveSwaraCounts = new Array(12).fill(0);
            renderTopLiveBars(liveSwaraCounts);
            const banner = document.getElementById("lockedShrutiBanner");
            const label = document.getElementById("lockedShrutiLabel");
            if (banner && label) {
              label.innerText = `🔒 Auto-Locked Sa = ${lockData.tonic_hz} Hz (Pa = ${lockData.pa_hz} Hz)`;
              banner.style.display = "flex";
            }
            if (!radelOn) {
              toggleRadelShruti();
            } else {
              updateRadelShrutiFreq(lockData.tonic_hz);
            }
            status.innerHTML = `🔒 <b>Shruti auto-locked to ${lockData.tonic_hz} Hz</b> & Sruthi Box started! Now sing your raga...`;
            const thinkEl = document.getElementById("liveThinkText");
            if (thinkEl) thinkEl.innerText = `🔒 Shruti locked (${lockData.tonic_hz} Hz) & Sruthi Box ON! Listening for raga phrases...`;
            const sumTitle = document.getElementById("liveRagaSummaryTitle");
            const sumSub = document.getElementById("liveRagaSummarySub");
            if (sumTitle) sumTitle.innerText = `🔒 Shruti Locked (${lockData.tonic_hz} Hz)`;
            if (sumSub) sumSub.innerText = "Listening for raga phrases...";
            liveInFlight = false;
            return;
          }
        }

        if (melodyStartSample > 0 && totalLen < melodyStartSample + audioContext.sampleRate * 0.8) {
          liveInFlight = false;
          return;
        }
        const analysisPcm = (melodyStartSample > 0) ? merged.slice(melodyStartSample) : merged;
        const wavBlob = encodeWav(analysisPcm, audioContext.sampleRate);
        const res = await fetch(buildIdentifyUrl(shruti, true), {
          method: "POST",
          body: wavBlob,
        });
        const data = await res.json();
        if (!isRecording) return;
        if (data && data.top && data.top.raga_name !== "No Singing Detected") {
          liveTonicHz = data.tonic_hz || liveTonicHz;
          const tSec = parseFloat((totalLen / audioContext.sampleRate).toFixed(1));
          const curRaga = data.top.raga_name;
          const conf = Math.round(data.top.confidence * 100);
          const swArr = data.top.detected_swaras || [];
          const sw = swArr.join(", ");
          const c2 = (data.candidates && data.candidates[1]) ? ` | #2: ${data.candidates[1].raga_name} (${Math.round(data.candidates[1].confidence * 100)}%)` : "";
          const thinkEl = document.getElementById("liveThinkText");
          if (thinkEl) thinkEl.innerText = `Thinking: ${curRaga} (${conf}%)${c2}`;
          const prev = liveHistory.length > 0 ? liveHistory[liveHistory.length - 1].raga_name : null;
          const flipped_from = (prev && prev !== curRaga) ? prev : null;
          liveHistory.push({ time_sec: tSec, raga_name: curRaga, confidence: data.top.confidence, swaras: swArr, flipped_from });
          const sumTitle = document.getElementById("liveRagaSummaryTitle");
          const sumSub = document.getElementById("liveRagaSummarySub");
          if (sumTitle) sumTitle.innerHTML = `<span style="color:#10b981;">🎵 ${curRaga}</span> <span style="font-size:0.9rem; color:#f59e0b;">(${conf}%)</span>`;
          if (sumSub) sumSub.innerText = `Swaras: ${sw || "--"}${c2}`;
          const totHits = liveSwaraCounts.reduce((a, b) => a + b, 0) || 1;
          renderTopLiveBars(liveSwaraCounts.map(c => c / totHits), liveActiveIdx, swArr);
          const liveBox = document.getElementById("liveFeedBox");
          if (liveBox) {
            liveBox.innerHTML = liveHistory.slice().reverse().map(item =>
              item.flipped_from
                ? `<div style="color:#f59e0b; font-weight:600;">⏱️ ${item.time_sec.toFixed(1)}s: 🔄 FLIPPED ${item.flipped_from} → ${item.raga_name} (${Math.round(item.confidence*100)}%) [${item.swaras.join(", ")}]</div>`
                : `<div style="color:var(--text);">⏱️ ${item.time_sec.toFixed(1)}s: <b>${item.raga_name}</b> (${Math.round(item.confidence*100)}%) <span style="color:var(--muted);">[${item.swaras.join(", ")}]</span></div>`
            ).join("");
          }
        }
      } catch (e) {
        // Ignore transient live polling errors
      } finally {
        liveInFlight = false;
      }
    }
    setTimeout(pollLiveRaga, 1000);
    livePollTimer = setInterval(pollLiveRaga, 1200);

  } catch(err) {
    status.innerHTML = "Microphone access error: " + err.message;
    isRecording = false;
    btn.className = "";
    btn.innerHTML = `<span id="micIcon">🎙️</span> <span>Start Singing</span>`;
  }
}

function stopRecording() {
  if (!isRecording) return;
  isRecording = false;
  if (radelOn) {
    toggleRadelShruti();
  }

  const btn = document.getElementById("micBtn");
  const status = document.getElementById("micStatus");
  const shruti = document.getElementById("shruti").value;

  if (recordingTimer) {
    clearInterval(recordingTimer);
    recordingTimer = null;
  }
  if (livePollTimer) {
    clearInterval(livePollTimer);
    livePollTimer = null;
  }

  btn.className = "";
  btn.innerHTML = `<span id="micIcon">⏳</span> <span>Analyzing ${elapsedSeconds}s of singing...</span>`;
  status.innerHTML = `Recording complete (${elapsedSeconds}s). Processing continuous pitch contour and matching ragas...`;

  if (currentInput) { currentInput.disconnect(); currentInput = null; }
  if (currentRecorderNode) { currentRecorderNode.disconnect(); currentRecorderNode = null; }
  if (currentStream) {
    currentStream.getTracks().forEach(track => track.stop());
    currentStream = null;
  }

  const vuBar = document.getElementById("vuBar");
  if (vuBar) vuBar.style.width = "0%";

  // Concatenate Float32Arrays
  const currentSr = audioContext ? audioContext.sampleRate : 44100;
  let totalLength = currentPcmBuffers.reduce((acc, b) => acc + b.length, 0);
  if (totalLength < currentSr * 1.0) {
    status.innerHTML = "Recording too short (less than 1s). Please sing for at least 3-5 seconds.";
    btn.innerHTML = `<span id="micIcon">🎙️</span> <span>Start Singing</span>`;
    return;
  }

  let fullPcm = new Float32Array(totalLength);
  let offset = 0;
  let maxAmp = 0;
  for (let b of currentPcmBuffers) {
    fullPcm.set(b, offset);
    offset += b.length;
    for (let k = 0; k < b.length; k += 8) {
      let a = Math.abs(b[k]);
      if (a > maxAmp) maxAmp = a;
    }
  }

  if (maxAmp < 0.005) {
    status.innerHTML = `⚠️ <b>Microphone input was completely silent (volume: 0.0).</b><br>Please check that your microphone is unmuted in Windows Sound Settings, or try testing directly via terminal: <code>python carnatic_cli.py listen</code>.`;
    btn.innerHTML = `<span id="micIcon">🎙️</span> <span>Start Singing</span>`;
    return;
  }

  // Encode to 16-bit PCM WAV using the actual audioContext sample rate
  const sr = audioContext ? audioContext.sampleRate : 44100;
  const finalPcm = (melodyStartSample > 0 && totalLength > melodyStartSample + sr * 2.0)
    ? fullPcm.slice(melodyStartSample)
    : fullPcm;
  const wavBlob = encodeWav(finalPcm, sr);
  sendAudioForIdentification(wavBlob, shruti, status);

  btn.innerHTML = `<span id="micIcon">🎙️</span> <span>Start Singing</span>`;
}

function encodeWav(samples, sampleRate) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  
  function writeString(view, offset, string) {
    for (let i = 0; i < string.length; i++) {
      view.setUint8(offset + i, string.charCodeAt(i));
    }
  }
  
  writeString(view, 0, 'RIFF');
  view.setUint32(4, 36 + samples.length * 2, true);
  writeString(view, 8, 'WAVE');
  writeString(view, 12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeString(view, 36, 'data');
  view.setUint32(40, samples.length * 2, true);
  
  // Float to 16-bit PCM
  let offset = 44;
  for (let i = 0; i < samples.length; i++, offset += 2) {
    let s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return new Blob([buffer], { type: 'audio/wav' });
}

async function testPreset(ragaKey) {
  const status = document.getElementById("fileStatus");
  const player = document.getElementById("presetPlayer");
  status.innerHTML = `Playing & analyzing preset sample: <b>${ragaKey}</b>...`;
  player.style.display = "block";
  player.src = `/api/preset_audio?name=${encodeURIComponent(ragaKey)}`;
  player.play().catch(() => {});
  try {
    const res = await fetch(`/api/preset?name=${encodeURIComponent(ragaKey)}`);
    const data = await res.json();
    renderResults(data);
    status.innerHTML = `Playing & analyzed <b>${ragaKey}</b> sample successfully.`;
  } catch(e) {
    status.innerHTML = `Error testing preset: ${e.message}`;
  }
}

async function uploadAudioFile() {
  const fileInput = document.getElementById("fileInput");
  const status = document.getElementById("micStatus");
  if (!fileInput.files.length) return;
  const file = fileInput.files[0];
  status.innerHTML = `Loading and decoding <b>${file.name}</b>...`;

  try {
    const arrayBuffer = await file.arrayBuffer();
    const tempCtx = new (window.AudioContext || window.webkitAudioContext)();
    const audioBuffer = await tempCtx.decodeAudioData(arrayBuffer);
    const channelData = audioBuffer.getChannelData(0);
    const wavBlob = encodeWAV(channelData, audioBuffer.sampleRate);
    status.innerHTML = `Analyzing <b>${file.name}</b> (${audioBuffer.duration.toFixed(1)}s)...`;
    sendAudioForIdentification(wavBlob, "auto", status);
  } catch(e) {
    status.innerHTML = `Processing <b>${file.name}</b> directly on server...`;
    sendAudioForIdentification(file, "auto", status);
  }
}

async function sendAudioForIdentification(audioBlob, shruti, statusEl) {
  try {
    const res = await fetch(buildIdentifyUrl(shruti, false), {
      method: "POST",
      headers: { "Content-Type": "audio/wav" },
      body: audioBlob
    });
    const data = await res.json();
    renderResults(data);
    statusEl.innerHTML = `Identified: <b>${data.top.raga_name}</b> (${Math.round(data.top.confidence * 100)}% confidence)`;
  } catch(e) {
    statusEl.innerHTML = `Error identifying raga: ${e.message}`;
  }
}

function renderResults(data, isLive = false) {
  const sec = document.getElementById("resultsSection");
  sec.style.display = "block";
  if (!isLive) sec.scrollIntoView({ behavior: "smooth" });

  const top = data.top;
  document.getElementById("winnerName").innerText = top.raga_name.toUpperCase();
  document.getElementById("winnerConf").innerText = `${Math.round(top.confidence * 100)}% Confidence`;
  document.getElementById("winnerDesc").innerText = top.description;

  const sumTitle = document.getElementById("liveRagaSummaryTitle");
  const sumSub = document.getElementById("liveRagaSummarySub");
  const c2 = (data.candidates && data.candidates[1]) ? ` | #2: ${data.candidates[1].raga_name} (${Math.round(data.candidates[1].confidence * 100)}%)` : "";
  if (sumTitle) sumTitle.innerHTML = `<span style="color:#10b981;">🎵 ${top.raga_name}</span> <span style="font-size:0.9rem; color:#f59e0b;">(${Math.round(top.confidence * 100)}%)</span>`;
  if (sumSub) sumSub.innerText = `Swaras: ${(top.detected_swaras || []).join(", ") || "--"}${c2}`;

  const noteNames = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];
  const midi = Math.round(69 + 12 * Math.log2(data.tonic_hz / 440));
  const noteLabel = noteNames[((midi % 12) + 12) % 12] + (Math.floor(midi / 12) - 1);

  const tags = document.getElementById("winnerTags");
  tags.innerHTML = `
    <span class="tag">Tonic (S): <b>${data.tonic_hz.toFixed(1)} Hz (${noteLabel})</b></span>
    <span class="tag">Duration: <b>${data.duration_sec.toFixed(1)}s</b></span>
    <span class="tag">Swaras: <b>${top.detected_swaras.join(", ")}</b></span>
  `;

  // Timeline
  const tBox = document.getElementById("timelineBox");
  const tList = document.getElementById("timelineList");
  if (data.timeline && data.timeline.length > 0) {
    tBox.style.display = "block";
    tList.innerHTML = data.timeline.map(step => {
      const badge = step.flipped_from
        ? `<span style="background:#f59e0b22; color:#f59e0b; padding:2px 8px; border-radius:99px; font-size:0.78rem; font-weight:600;">🔄 FLIPPED from ${step.flipped_from}</span>`
        : `<span style="color:var(--muted); font-size:0.78rem;">Held</span>`;
      return `
        <div style="display:flex; align-items:center; justify-content:space-between; background:#0f172a; padding:7px 10px; border-radius:6px; border-left:3px solid ${step.flipped_from ? '#f59e0b' : 'var(--accent)'};">
          <div>
            <b style="color:var(--accent);">${step.time_sec.toFixed(1)}s</b> →
            <b style="color:var(--text);">${step.raga_name}</b> (${Math.round(step.confidence * 100)}%)
            <span style="color:var(--muted); margin-left:6px;">[${step.swaras.join(", ")}]</span>
          </div>
          ${badge}
        </div>
      `;
    }).join("");
  } else {
    tBox.style.display = "none";
  }

  // Prayogas
  const pList = document.getElementById("prayogaList");
  const pBox = document.getElementById("prayogaBox");
  if (top.matched_prayogas && top.matched_prayogas.length > 0) {
    pBox.style.display = "block";
    pList.innerHTML = top.matched_prayogas.map(p => `<li>${p}</li>`).join("");
  } else {
    pBox.style.display = "none";
  }

  // Chart
  const chart = document.getElementById("swaraChart");
  chart.innerHTML = "";
  let maxE = Math.max(...data.swara_energies);
  data.swara_energies.forEach((energy, idx) => {
    let pct = maxE > 0 ? (energy / maxE) * 100 : 0;
    let swaraName = swaraLabels[idx].split(" ")[0];
    let isActive = top.detected_swaras.includes(swaraName);
    chart.innerHTML += `
      <div class="chart-row">
        <div class="chart-label">${swaraLabels[idx]}</div>
        <div class="chart-bar-wrap">
          <div class="chart-bar ${isActive ? 'active-swara' : ''}" style="width: ${pct}%"></div>
        </div>
        <div class="chart-val">${(energy * 100).toFixed(1)}%</div>
      </div>
    `;
  });

  if (!isLive && data.swara_energies) {
    renderTopLiveBars(data.swara_energies, -1, top.detected_swaras);
  }

  // Table
  const table = document.getElementById("candidateTable");
  table.innerHTML = data.candidates.map((c, i) => `
    <tr style="border-bottom:1px solid #1e293b;">
      <td style="padding:6px;">${i+1}</td>
      <td style="padding:6px; font-weight:600; color:var(--text);">${c.raga_name}</td>
      <td style="padding:6px; color:var(--accent); font-weight:600;">${(c.confidence*100).toFixed(1)}%</td>
      <td style="padding:6px; color:#38bdf8;">${c.dyad_similarity !== undefined ? c.dyad_similarity.toFixed(2) : '-'}</td>
      <td style="padding:6px;">${c.pcd_similarity.toFixed(2)}</td>
      <td style="padding:6px;">${c.swara_consistency.toFixed(2)}</td>
    </tr>
  `).join("");
}
</script>
</body>
</html>
"""


class RagaHTTPHandler(BaseHTTPRequestHandler):
    identifier = RagaIdentifier()

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_TEMPLATE.encode("utf-8"))
        elif self.path.startswith("/api/preset_audio"):
            qs = parse_qs(urlparse(self.path).query)
            preset_name = qs.get("name", ["mohanam"])[0].lower()
            file_path = os.path.join(current_dir, "benchmark_audio", f"{preset_name}_test.wav")
            if os.path.isfile(file_path):
                with open(file_path, "rb") as f:
                    data = f.read()
                self.send_response(200)
                self.send_header("Content-Type", "audio/wav")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            else:
                self.send_error(404, "Preset audio file not found")
        elif self.path.startswith("/api/preset"):
            qs = parse_qs(urlparse(self.path).query)
            preset_name = qs.get("name", ["mohanam"])[0].lower()
            file_path = os.path.join(current_dir, "benchmark_audio", f"{preset_name}_test.wav")
            if os.path.isfile(file_path):
                track_data = load_audio_and_track_pitch(file_path)
                preds = self.identifier.identify_raga(track_data["cents_folded"], track_data["confidences"], top_k=5)
                payload = self._build_json_payload(track_data, preds)
                self._send_json(payload)
            else:
                self.send_error(404, "Preset file not found")
        elif self.path.startswith("/api/record_hardware"):
            import sounddevice as sd
            qs = parse_qs(urlparse(self.path).query)
            duration = float(qs.get("duration", [12.0])[0])
            shruti_item = qs.get("shruti", ["auto"])[0]
            
            user_shruti_hz = None
            if shruti_item != 'auto':
                from carnatic_ai.pitch import SHRUTI_FREQUENCIES
                user_shruti_hz = SHRUTI_FREQUENCIES.get(shruti_item.upper())

            sr = 22050
            rec = sd.rec(int(duration * sr), samplerate=sr, channels=1, dtype='float32')
            sd.wait()
            rec = np.squeeze(rec)
            
            tmp_in = os.path.join(current_dir, "web_temp.wav")
            sf.write(tmp_in, rec, sr)

            track_data = load_audio_and_track_pitch(tmp_in, user_tonic_hz=user_shruti_hz)
            preds = self.identifier.identify_raga(
                track_data["cents_folded"],
                track_data["confidences"],
                top_k=5,
                cents_unfolded=track_data.get("cents_unfolded"),
            )
            payload = self._build_json_payload(track_data, preds)
            self._send_json(payload)
        elif self.path.startswith("/api/tanpura"):
            qs = parse_qs(urlparse(self.path).query)
            shruti_item = qs.get("shruti", ["D3"])[0]
            from carnatic_ai.pitch import SHRUTI_FREQUENCIES
            tonic_hz = SHRUTI_FREQUENCIES.get(shruti_item.upper(), 146.83)
            
            tanpura_audio = generate_tanpura_cycle(tonic_hz=tonic_hz, sr=22050, total_cycles=3)
            buf = io.BytesIO()
            sf.write(buf, tanpura_audio, 22050, format='WAV')
            data = buf.getvalue()
            
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        else:
            self.send_error(404)

    def do_POST(self):
        if self.path.startswith("/api/lock_shruti"):
            content_len = int(self.headers.get("Content-Length", 0))
            if content_len > 0:
                audio_bytes = self.rfile.read(content_len)
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tf.write(audio_bytes)
                    tmp_in = tf.name
                try:
                    audio, sr = sf.read(tmp_in)
                    if audio.ndim > 1:
                        audio = np.mean(audio, axis=1)
                    if sr != 22050:
                        from scipy import signal as sp_sig
                        audio = sp_sig.resample(audio, int(len(audio) * 22050 / sr))
                        sr = 22050
                    _, pitches, confs = yin_pitch_track(audio, sr=sr, f_max=1600.0)
                    vp = pitches[(confs >= 0.45) & (pitches >= 70.0) & (pitches <= 1600.0)]
                    if len(vp) < 10:
                        self._send_json({"tonic_hz": None})
                        return
                    vp_reg = vp.copy()
                    while np.median(vp_reg) > 320.0:
                        vp_reg = vp_reg / 2.0
                    cands = np.linspace(85.0, 310.0, 451)
                    best_s, best_sc = 146.83, -1.0
                    for s_c in cands:
                        cents = (1200.0 * np.log2(vp / s_c)) % 1200.0
                        ds = np.minimum(cents, 1200.0 - cents)
                        dp = np.abs(cents - 701.955)
                        ss = np.sum(np.exp(-0.5 * (ds / 28.0) ** 2))
                        sp = np.sum(np.exp(-0.5 * (dp / 28.0) ** 2))
                        fb = np.sum(vp_reg < s_c * 0.88) / len(vp_reg)
                        fi = np.sum((vp_reg >= s_c * 0.88) & (vp_reg <= s_c * 2.15)) / len(vp_reg)
                        sc = (ss * 2.0 + sp * 2.0) * (fi ** 1.2) * max(0.05, 1.0 - fb * 2.5)
                        if sc > best_sc:
                            best_sc = sc
                            best_s = float(s_c)
                    from carnatic_ai.pitch import refine_tonic_around
                    locked_hz = refine_tonic_around(best_s, vp, cent_radius=30.0)
                    print(f"[LockShruti] Sa={locked_hz:.1f}Hz, Pa={locked_hz*1.5:.1f}Hz", flush=True)
                    self._send_json({"tonic_hz": round(locked_hz, 2), "pa_hz": round(locked_hz * 1.5, 2)})
                finally:
                    if os.path.exists(tmp_in):
                        try:
                            os.remove(tmp_in)
                        except OSError:
                            pass
                return
        if self.path.startswith("/api/identify"):
            qs = parse_qs(urlparse(self.path).query)
            shruti_item = qs.get("shruti", ["auto"])[0]
            tonic_param = qs.get("tonic_hz", [None])[0]
            is_live = qs.get("live", ["0"])[0] == "1"

            content_len = int(self.headers.get("Content-Length", 0))
            if content_len > 0:
                audio_bytes = self.rfile.read(content_len)
                user_shruti_hz = None
                if tonic_param is not None:
                    try:
                        user_shruti_hz = float(tonic_param)
                    except ValueError:
                        user_shruti_hz = None
                elif shruti_item != 'auto':
                    from carnatic_ai.pitch import SHRUTI_FREQUENCIES
                    user_shruti_hz = SHRUTI_FREQUENCIES.get(shruti_item.upper())

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                    tf.write(audio_bytes)
                    tmp_in = tf.name

                if not is_live:
                    try:
                        with open(os.path.join(current_dir, "last_web_upload.wav"), "wb") as lf:
                            lf.write(audio_bytes)
                    except OSError:
                        pass

                try:
                    track_data = load_audio_and_track_pitch(tmp_in, user_tonic_hz=user_shruti_hz)
                    preds = self._identify_joint(track_data, user_shruti_hz)
                    payload = self._build_json_payload(track_data, preds, include_timeline=(not is_live))
                    if not is_live:
                        top_name = preds[0].raga_name if preds else "None"
                        top_conf = preds[0].confidence * 100 if preds else 0.0
                        sw_str = ",".join(preds[0].detected_swaras) if preds else ""
                        print(f"[Identify] tonic={track_data['tonic_hz']:.1f}Hz, dur={track_data['audio_duration_sec']:.1f}s, swaras=[{sw_str}], top={top_name} ({top_conf:.1f}%)", flush=True)
                    self._send_json(payload)
                finally:
                    if os.path.exists(tmp_in):
                        try:
                            os.remove(tmp_in)
                        except OSError:
                            pass
                return

            self.send_error(400, "Bad Request")

    def _identify_joint(self, track_data, user_shruti_hz):
        """
        When Shruti is Auto, ascertains the list of pitch peaks first and jointly evaluates
        (candidate_tonic, raga) pairs rather than locking onto a single early tonic guess.
        """
        if user_shruti_hz is not None and user_shruti_hz > 0:
            return self.identifier.identify_raga(
                track_data["cents_folded"],
                track_data["confidences"],
                top_k=5,
                cents_unfolded=track_data.get("cents_unfolded"),
            )

        pitches = track_data["pitches_hz"]
        confs = track_data["confidences"]
        cands = extract_pitch_candidates(pitches, confs)
        best_joint = -1.0
        best_state = None
        cross_shruti_hyps = []
        for hz, prior in cands:
            c_unf = hz_to_cents(pitches, hz)
            c_fold = fold_cents_to_octave(c_unf)
            preds = self.identifier.identify_raga(c_fold, confs, top_k=5, cents_unfolded=c_unf)
            if not preds:
                continue
            joint = 0.72 * preds[0].confidence + 0.28 * prior
            cross_shruti_hyps.append((joint, preds[0]))
            if joint > best_joint:
                best_joint = joint
                best_state = (hz, c_unf, c_fold, preds)

        if best_state is not None:
            hz, c_unf, c_fold, preds = best_state
            track_data["tonic_hz"] = hz
            track_data["cents_unfolded"] = c_unf
            track_data["cents_folded"] = c_fold
            # Surface distinct top raga hypotheses across alternate Shruti candidates
            cross_shruti_hyps.sort(key=lambda x: x[0], reverse=True)
            merged = [preds[0]]
            seen_names = {preds[0].raga_name}
            for _, alt_p in cross_shruti_hyps:
                if alt_p.raga_name not in seen_names:
                    seen_names.add(alt_p.raga_name)
                    merged.append(alt_p)
                if len(merged) >= 5:
                    break
            for p in preds:
                if len(merged) >= 5:
                    break
                if p.raga_name not in seen_names:
                    seen_names.add(p.raga_name)
                    merged.append(p)
            return merged

        return self.identifier.identify_raga(
            track_data["cents_folded"],
            confs,
            top_k=5,
            cents_unfolded=track_data.get("cents_unfolded"),
        )

    def _compute_timeline(self, track_data, step_sec: float = 2.5):
        """
        Computes cumulative raga predictions at 2.5s intervals using the resolved tonic,
        highlighting the exact timestamps where a newly introduced swara flips the raga.
        """
        times = track_data.get("times")
        cents_f = track_data.get("cents_folded")
        confs = track_data.get("confidences")
        cents_u = track_data.get("cents_unfolded")
        dur = float(track_data.get("audio_duration_sec", 0.0))
        if times is None or cents_f is None or confs is None or dur < 2.0:
            return []

        timeline = []
        prev_raga = None
        t_cur = step_sec
        while t_cur < dur + 0.5:
            t_end = min(t_cur, dur)
            idx_end = int(np.searchsorted(times, t_end, side="right"))
            if idx_end >= 20:
                cu_slice = cents_u[:idx_end] if cents_u is not None else None
                preds = self.identifier.identify_raga(
                    cents_f[:idx_end],
                    confs[:idx_end],
                    top_k=1,
                    cents_unfolded=cu_slice,
                )
                if preds:
                    top = preds[0]
                    flipped_from = prev_raga if (prev_raga is not None and top.raga_name != prev_raga) else None
                    timeline.append({
                        "time_sec": round(t_end, 1),
                        "raga_name": top.raga_name,
                        "confidence": round(float(top.confidence), 3),
                        "swaras": top.detected_swaras,
                        "flipped_from": flipped_from,
                    })
                    prev_raga = top.raga_name
            if t_end >= dur:
                break
            t_cur += step_sec
        return timeline

    def _build_json_payload(self, track_data, preds, include_timeline: bool = True):
        if not preds:
            return {
                "tonic_hz": float(track_data["tonic_hz"]),
                "duration_sec": float(track_data["audio_duration_sec"]),
                "swara_energies": [0.0] * 12,
                "top": {
                    "raga_name": "No Singing Detected",
                    "confidence": 0.0,
                    "description": "Audio was silent or no sustained musical notes were heard. Please ensure your microphone is capturing sound.",
                    "detected_swaras": [],
                    "matched_prayogas": [],
                },
                "candidates": []
            }

        pcd = self.identifier.compute_observed_pcd(track_data["cents_folded"], track_data["confidences"])
        
        swara_energies = []
        for st in range(12):
            cent_val = SWARASTHANA_CENTS[st]
            bin_idx = int(round(cent_val / self.identifier.bin_width)) % self.identifier.num_bins
            indices = [(bin_idx + offset) % self.identifier.num_bins for offset in range(-3, 4)]
            e = float(np.sum(pcd[indices]))
            swara_energies.append(e)

        total_e = sum(swara_energies) + 1e-9
        swara_energies = [e / total_e for e in swara_energies]

        timeline = self._compute_timeline(track_data) if include_timeline else []
        top_pred = preds[0] if preds else None
        return {
            "tonic_hz": float(track_data["tonic_hz"]),
            "duration_sec": float(track_data["audio_duration_sec"]),
            "swara_energies": swara_energies,
            "timeline": timeline,
            "top": {
                "raga_name": top_pred.raga_name if top_pred else "Unknown",
                "confidence": top_pred.confidence if top_pred else 0.0,
                "description": top_pred.description if top_pred else "",
                "detected_swaras": top_pred.detected_swaras if top_pred else [],
                "matched_prayogas": top_pred.matched_prayogas if top_pred else [],
            },
            "candidates": [
                {
                    "raga_name": p.raga_name,
                    "confidence": p.confidence,
                    "pcd_similarity": p.pcd_similarity,
                    "dyad_similarity": getattr(p, "dyad_similarity", 0.0),
                    "swara_consistency": p.swara_consistency,
                }
                for p in preds
            ]
        }

    def _send_json(self, data):
        body = json.dumps(data).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def run_web_server(port=8080):
    server = ThreadingHTTPServer(("0.0.0.0", port), RagaHTTPHandler)
    print(f"🚀 Carnatic Raga AI Web Tester running on:")
    print(f"   • On this Computer: http://127.0.0.1:{port}")
    print(f"   • On your Phone (same Wi-Fi): http://192.168.1.6:{port}")
    print("Press Ctrl+C to stop the server.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


if __name__ == "__main__":
    env_port = int(os.environ.get("PORT", 8080))
    port = int(sys.argv[1]) if len(sys.argv) > 1 else env_port
    run_web_server(port)
