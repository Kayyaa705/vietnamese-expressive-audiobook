"""Web Demo Studio for Emotional Vietnamese Audiobook Production (KQ1MT3).

Combines:
- FastAPI backend with Dynamic Safe RAM & VRAM Lifecycle Management.
- Fine-tuned Qwen2.5-0.5B-Emotion-LoRA for context-aware emotion & character labeling.
- Calibrated VieNeu-TTS (48kHz Mono, 23 voices, locked T=0.40).
- Pure Vanilla CSS/JS glassmorphic dark-mode interface with live audio playback.
"""
from __future__ import annotations

import os
import sys
import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn
import soundfile as sf
import numpy as np
import torch

from v4_end_to_end_audiobook import (
    DynamicMemoryManager,
    parse_script_into_units,
    LLMEmotionAnalyzer,
    CalibratedAudiobookSynthesizer,
    CALIBRATION_FILE
)
from run_audiobook_scenarios import SCENARIOS

app = FastAPI(title="VieNeu-TTS Emotional Audiobook Studio", version="1.0.0")

STUDIO_OUT_DIR = Path("E:/KLTN/AB/Output_adversarial_pilot_20261022/studio_web")
STUDIO_OUT_DIR.mkdir(parents=True, exist_ok=True)

mem_mgr = DynamicMemoryManager(safety_headroom_gb=5.0)

# Load 23 voices from calibration
calib_data = json.loads(CALIBRATION_FILE.read_text(encoding="utf-8"))
VOICES_INFO = calib_data.get("voices", {})

# Global cached synthesizer instance to avoid re-loading on each synthesis
GLOBAL_SYNTH: Optional[CalibratedAudiobookSynthesizer] = None


@app.get("/api/hardware", response_class=JSONResponse)
def get_hardware_telemetry():
    ram = mem_mgr.get_ram_status()
    vram = mem_mgr.get_vram_status()
    return {
        "status": "ok",
        "ram": ram,
        "vram": vram
    }


@app.get("/api/voices", response_class=JSONResponse)
def get_voices():
    return {
        "status": "ok",
        "voices": VOICES_INFO
    }


@app.get("/api/presets", response_class=JSONResponse)
def get_presets():
    return {
        "status": "ok",
        "presets": SCENARIOS
    }


@app.post("/api/parse_script", response_class=JSONResponse)
async def api_parse_script(req: Request):
    data = await req.json()
    text = data.get("text", "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Văn bản kịch bản trống.")

    units = parse_script_into_units(text)
    # Extract unique characters
    characters = sorted(list(set(u["character"] for u in units)))
    return {
        "status": "ok",
        "units": units,
        "characters": characters
    }


@app.post("/api/analyze_emotions", response_class=JSONResponse)
async def api_analyze_emotions(req: Request):
    data = await req.json()
    units = data.get("units", [])
    if not units:
        raise HTTPException(status_code=400, detail="Danh sách phân đoạn trống.")

    # Stage 1: Load LLM & analyze
    t0 = time.time()
    llm = LLMEmotionAnalyzer()
    llm.load_model()
    labeled = llm.analyze_units(units, batch_size=4)
    llm.unload()  # VRAM hand-off immediately
    duration = time.time() - t0

    return {
        "status": "ok",
        "segments": labeled,
        "analysis_time_s": round(duration, 2)
    }


@app.post("/api/synthesize", response_class=JSONResponse)
async def api_synthesize(req: Request):
    global GLOBAL_SYNTH
    data = await req.json()
    segments = data.get("segments", [])
    voice_map = data.get("voice_map", {})
    book_title = data.get("title", "Audiobook_Custom").replace(" ", "_")

    if not segments:
        raise HTTPException(status_code=400, detail="Không có phân đoạn thoại nào để tổng hợp.")

    # Lazy-load TTS if not yet loaded
    if GLOBAL_SYNTH is None:
        mem_mgr.clean_vram()
        GLOBAL_SYNTH = CalibratedAudiobookSynthesizer()

    run_dir = STUDIO_OUT_DIR / f"{book_title}_{int(time.time())}"
    run_dir.mkdir(parents=True, exist_ok=True)

    expressive_mode = data.get("expressive_mode", "high_drama")

    result = GLOBAL_SYNTH.synthesize_audiobook(
        segments=segments,
        character_voice_map=voice_map,
        output_dir=run_dir,
        book_title=book_title,
        expressive_mode=expressive_mode
    )

    rel_wav_url = f"/api/audio/{run_dir.name}/{book_title}.wav"
    return {
        "status": "ok",
        "wav_url": rel_wav_url,
        "duration_s": result["duration_s"],
        "gen_time_s": result["gen_time_s"],
        "rtf": result["rtf"],
        "timeline": result["timeline"]
    }


@app.get("/api/audio/{folder}/{filename}")
def get_audio_file(folder: str, filename: str):
    file_path = STUDIO_OUT_DIR / folder / filename
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="File âm thanh không tồn tại.")
    return FileResponse(path=str(file_path), media_type="audio/wav")


@app.get("/", response_class=HTMLResponse)
def index_page():
    html_content = """<!DOCTYPE html>
<html lang="vi">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>VieNeu-TTS Studio — Sách Nói Tiếng Việt Đa Vai Cảm Xúc</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {
      --bg: #0a0d14;
      --card-bg: rgba(20, 27, 45, 0.7);
      --card-border: rgba(255, 255, 255, 0.08);
      --accent-primary: #38bdf8;
      --accent-purple: #c084fc;
      --accent-green: #34d399;
      --accent-rose: #fb7185;
      --accent-amber: #fbbf24;
      --text: #f1f5f9;
      --text-muted: #94a3b8;
      --radius: 14px;
    }

    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: 'Outfit', -apple-system, sans-serif;
      background: radial-gradient(circle at 10% 20%, #0e1628 0%, #07090e 90%);
      color: var(--text);
      min-height: 100vh;
      padding: 24px;
    }

    .container {
      max-width: 1300px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 24px;
    }

    /* HEADER */
    header {
      display: flex;
      justify-content: space-between;
      align-items: center;
      background: var(--card-bg);
      backdrop-filter: blur(16px);
      border: 1px solid var(--card-border);
      border-radius: var(--radius);
      padding: 20px 28px;
    }
    .brand {
      display: flex;
      align-items: center;
      gap: 14px;
    }
    .logo-badge {
      background: linear-gradient(135deg, var(--accent-primary), var(--accent-purple));
      width: 44px;
      height: 44px;
      border-radius: 12px;
      display: flex;
      align-items: center;
      justify-content: center;
      font-weight: 700;
      font-size: 20px;
      color: #000;
      box-shadow: 0 4px 20px rgba(56, 189, 248, 0.35);
    }
    .brand h1 { font-size: 20px; font-weight: 700; }
    .brand p { font-size: 13px; color: var(--text-muted); }

    /* HARDWARE TELEMETRY */
    .telemetry {
      display: flex;
      gap: 16px;
    }
    .gauge {
      background: rgba(10, 15, 28, 0.8);
      border: 1px solid var(--card-border);
      border-radius: 10px;
      padding: 8px 16px;
      display: flex;
      flex-direction: column;
      gap: 4px;
    }
    .gauge-label { font-size: 11px; text-transform: uppercase; color: var(--text-muted); font-weight: 600; letter-spacing: 0.5px; }
    .gauge-val { font-family: 'JetBrains Mono', monospace; font-size: 13px; font-weight: 600; color: var(--accent-primary); }

    /* GRID WORKSPACE */
    .workspace {
      display: grid;
      grid-template-columns: 460px 1fr;
      gap: 24px;
    }

    .card {
      background: var(--card-bg);
      backdrop-filter: blur(16px);
      border: 1px solid var(--card-border);
      border-radius: var(--radius);
      padding: 24px;
      display: flex;
      flex-direction: column;
      gap: 18px;
    }
    .card-title {
      font-size: 16px;
      font-weight: 600;
      display: flex;
      align-items: center;
      gap: 10px;
      color: var(--accent-primary);
    }

    /* CONTROLS */
    label { font-size: 13px; font-weight: 500; color: var(--text-muted); }
    textarea, select, input {
      width: 100%;
      background: rgba(10, 15, 28, 0.9);
      border: 1px solid var(--card-border);
      border-radius: 10px;
      padding: 12px 14px;
      color: var(--text);
      font-family: inherit;
      font-size: 14px;
      outline: none;
      transition: border 0.2s, box-shadow 0.2s;
    }
    textarea:focus, select:focus, input:focus {
      border-color: var(--accent-primary);
      box-shadow: 0 0 0 3px rgba(56, 189, 248, 0.15);
    }
    textarea { height: 180px; resize: vertical; line-height: 1.6; }

    .btn {
      background: linear-gradient(135deg, #0284c7, #38bdf8);
      color: #000;
      font-weight: 600;
      font-size: 14px;
      border: none;
      border-radius: 10px;
      padding: 12px 20px;
      cursor: pointer;
      display: flex;
      align-items: center;
      justify-content: center;
      gap: 8px;
      transition: transform 0.15s, box-shadow 0.2s, filter 0.2s;
    }
    .btn:hover {
      transform: translateY(-1px);
      box-shadow: 0 6px 20px rgba(56, 189, 248, 0.35);
      filter: brightness(1.1);
    }
    .btn:active { transform: translateY(0); }
    .btn-secondary {
      background: rgba(255, 255, 255, 0.08);
      color: var(--text);
    }
    .btn-secondary:hover { background: rgba(255, 255, 255, 0.14); box-shadow: none; }
    .btn-emerald {
      background: linear-gradient(135deg, #059669, #34d399);
      color: #000;
    }

    /* SEGMENTS LIST */
    .segments-container {
      max-height: 540px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 12px;
      padding-right: 6px;
    }
    .segment-card {
      background: rgba(10, 15, 28, 0.6);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      padding: 14px 18px;
      display: flex;
      flex-direction: column;
      gap: 10px;
      transition: border-color 0.2s;
    }
    .segment-card.active { border-color: var(--accent-primary); background: rgba(56, 189, 248, 0.08); }
    .segment-header {
      display: flex;
      justify-content: space-between;
      align-items: center;
    }
    .char-badge {
      font-size: 12px;
      font-weight: 600;
      padding: 3px 10px;
      border-radius: 20px;
      background: rgba(192, 132, 252, 0.2);
      color: var(--accent-purple);
      border: 1px solid rgba(192, 132, 252, 0.3);
    }
    .emo-select {
      width: auto;
      padding: 4px 10px;
      font-size: 12px;
      border-radius: 8px;
    }
    .segment-text { font-size: 14px; line-height: 1.5; color: #e2e8f0; }

    .slider-row {
      display: flex;
      align-items: center;
      gap: 12px;
      font-size: 12px;
      color: var(--text-muted);
    }
    .slider-row input[type="range"] {
      flex: 1;
      height: 4px;
      background: rgba(255, 255, 255, 0.1);
      cursor: pointer;
    }

    /* AUDIO PLAYER */
    .player-section {
      margin-top: 10px;
      padding: 16px;
      background: rgba(10, 15, 28, 0.8);
      border: 1px solid var(--card-border);
      border-radius: 12px;
      display: flex;
      flex-direction: column;
      gap: 12px;
    }
    audio { width: 100%; border-radius: 8px; outline: none; }

    .stats-row {
      display: flex;
      gap: 16px;
      font-size: 12px;
      color: var(--text-muted);
    }
    .stat-pill {
      background: rgba(255, 255, 255, 0.04);
      padding: 4px 10px;
      border-radius: 6px;
      font-family: 'JetBrains Mono', monospace;
    }
    .mode-select {
      background: rgba(251, 191, 36, 0.12);
      border: 1px solid rgba(251, 191, 36, 0.4);
      color: var(--accent-amber);
      font-size: 13px;
      font-weight: 600;
      padding: 7px 12px;
      border-radius: 10px;
      cursor: pointer;
      outline: none;
      transition: all 0.2s;
    }
    .mode-select:hover {
      background: rgba(251, 191, 36, 0.2);
      box-shadow: 0 0 12px rgba(251, 191, 36, 0.25);
    }
    .mode-select option {
      background: #0f172a;
      color: #f8fafc;
    }
    .segment-text-edit {
      width: 100%;
      height: 60px;
      padding: 8px 12px;
      font-size: 13.5px;
      line-height: 1.5;
      background: rgba(10, 15, 28, 0.5);
      color: #f1f5f9;
      border: 1px solid rgba(255, 255, 255, 0.1);
      border-radius: 8px;
      resize: vertical;
      font-family: inherit;
      transition: border-color 0.2s;
    }
    .segment-text-edit:focus {
      border-color: var(--accent-primary);
      box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2);
    }
  </style>
</head>
<body>
  <div class="container">
    <!-- HEADER -->
    <header>
      <div class="brand">
        <div class="logo-badge">V</div>
        <div>
          <h1>VieNeu-TTS Emotional Audiobook Studio</h1>
          <p>KLTN: Hệ thống Sách nói Tiếng Việt Đa vai Cảm xúc (AR-NAR + LLM Qwen2.5)</p>
        </div>
      </div>
      <div class="telemetry">
        <div class="gauge">
          <span class="gauge-label">RAM Khả dụng</span>
          <span class="gauge-val" id="ram-val">-- GB</span>
        </div>
        <div class="gauge">
          <span class="gauge-label">VRAM RTX 2050</span>
          <span class="gauge-val" id="vram-val">-- MB</span>
        </div>
      </div>
    </header>

    <!-- WORKSPACE -->
    <div class="workspace">
      <!-- LEFT PANEL: SCRIPT & VOICES -->
      <div class="card">
        <div class="card-title">📖 Kịch Bản & Thiết Lập Giọng Đọc</div>

        <div>
          <label>Kịch bản mẫu chuẩn hóa (Benchmarks):</label>
          <select id="preset-select">
            <option value="">-- Tự nhập kịch bản tùy ý --</option>
          </select>
        </div>

        <div>
          <label>Nội dung kịch bản đối thoại:</label>
          <textarea id="script-input" placeholder="Ví dụ:
Người dẫn chuyện: Đêm đã về khuya, ánh trăng rọi qua khe cửa.
Chí Phèo: Tao muốn làm người lương thiện!
Thị Nở: Ông cứ bình tĩnh, ăn bát cháo hành này đi!"></textarea>
        </div>

        <button class="btn btn-secondary" id="btn-parse">🔍 Tách Lời Thoại & Phân Nhân Vật</button>

        <div id="voice-mapping-area" style="display:none; flex-direction:column; gap:10px;">
          <label>Ánh xạ Nhân vật &rarr; Giọng đọc Hiệu chuẩn (23 Archetypes):</label>
          <div id="voice-mapping-list" style="display:flex; flex-direction:column; gap:8px;"></div>
        </div>

        <button class="btn" id="btn-analyze" style="display:none;">
          ⚡ Phân Tích Cảm Xúc (Qwen2.5-0.5B-Emotion)
        </button>
      </div>

      <!-- RIGHT PANEL: TIMELINE & SYNTHESIS -->
      <div class="card">
        <div class="card-title" style="justify-content: space-between; flex-wrap: wrap; gap: 10px;">
          <span>🎭 Dòng Thời Gian Lời Thoại (Timeline & Controls)</span>
          <div style="display:flex; align-items:center; gap:10px;">
            <select id="expressive-mode-select" class="mode-select" title="Chọn cấp độ biểu cảm âm học">
              <option value="high_drama" selected>🔥 Kịch Nghệ Cao Độ (High Drama: Gain tới 2.0x, T=0.60)</option>
              <option value="balanced">🛡️ Sách Nói An Toàn (Balanced: Gain tới 1.45x, T=0.50)</option>
              <option value="standard">⚪ Tiêu Chuẩn Studio (Standard: Gain 1.0x, T=0.40)</option>
            </select>
            <button class="btn btn-emerald" id="btn-synthesize" style="display:none; font-size:13px; padding:8px 16px;">
              🎙️ Tổng Hợp Sách Nói
            </button>
          </div>
        </div>

        <div class="segments-container" id="segments-list">
          <p style="color:var(--text-muted); font-size:14px; text-align:center; margin-top:80px;">
            Nhập kịch bản hoặc chọn mẫu bên trái, sau đó nhấn "Tách Lời Thoại".
          </p>
        </div>

        <!-- PLAYER SECTION -->
        <div class="player-section" id="player-area" style="display:none;">
          <div style="font-weight:600; font-size:14px; color:var(--accent-green);">
            🎉 Sách nói đã được xuất bản thành công!
          </div>
          <audio id="master-audio" controls></audio>
          <div class="stats-row">
            <span class="stat-pill" id="stat-duration">Thời lượng: --s</span>
            <span class="stat-pill" id="stat-gen-time">Thời gian sinh: --s</span>
            <span class="stat-pill" id="stat-rtf">RTF: --x</span>
          </div>
        </div>
      </div>
    </div>
  </div>

  <script>
    let currentUnits = [];
    let currentSegments = [];
    let voicesData = {};
    let presetsData = {};

    // 1. Initial Load Telemetry & Voices
    async function updateTelemetry() {
      try {
        const res = await fetch('/api/hardware');
        const data = await res.json();
        document.getElementById('ram-val').innerText = `${data.ram.available_gb.toFixed(1)} GB`;
        document.getElementById('vram-val').innerText = `${data.vram.allocated_mb.toFixed(0)} MB`;
      } catch (e) {}
    }
    setInterval(updateTelemetry, 4000);
    updateTelemetry();

    async function loadInitialData() {
      const [vRes, pRes] = await Promise.all([fetch('/api/voices'), fetch('/api/presets')]);
      voicesData = (await vRes.json()).voices;
      presetsData = (await pRes.json()).presets;

      const pSelect = document.getElementById('preset-select');
      for (const [key, p] of Object.entries(presetsData)) {
        const opt = document.createElement('option');
        opt.value = key;
        opt.innerText = `${p.title} (${p.genre})`;
        pSelect.appendChild(opt);
      }
    }
    loadInitialData();

    // Preset select listener
    document.getElementById('preset-select').addEventListener('change', (e) => {
      const key = e.target.value;
      if (key && presetsData[key]) {
        document.getElementById('script-input').value = presetsData[key].text;
      }
    });

    // 2. Parse Script
    document.getElementById('btn-parse').addEventListener('click', async () => {
      const text = document.getElementById('script-input').value.trim();
      if (!text) return alert('Vui lòng nhập nội dung kịch bản.');

      const res = await fetch('/api/parse_script', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({text})
      });
      const data = await res.json();
      currentUnits = data.units;

      // Render voice mapping
      const mappingList = document.getElementById('voice-mapping-list');
      mappingList.innerHTML = '';
      const presetKey = document.getElementById('preset-select').value;
      const presetVoiceMap = (presetsData[presetKey] && presetsData[presetKey].voice_map) || {};

      data.characters.forEach(char => {
        const row = document.createElement('div');
        row.style.display = 'flex';
        row.style.alignItems = 'center';
        row.style.gap = '10px';

        const label = document.createElement('span');
        label.innerText = char;
        label.style.width = '140px';
        label.style.fontWeight = '600';
        label.style.fontSize = '13px';

        const select = document.createElement('select');
        select.dataset.char = char;
        for (const [vName, vInfo] of Object.entries(voicesData)) {
          const opt = document.createElement('option');
          opt.value = vName;
          opt.innerText = `${vName} (${vInfo.region} - ${vInfo.archetype})`;
          if (presetVoiceMap[char] === vName) opt.selected = true;
          select.appendChild(opt);
        }

        row.appendChild(label);
        row.appendChild(select);
        mappingList.appendChild(row);
      });

      document.getElementById('voice-mapping-area').style.display = 'flex';
      document.getElementById('btn-analyze').style.display = 'flex';

      // Render placeholder units in timeline
      renderUnitsList(currentUnits);
    });

    function renderUnitsList(units) {
      const container = document.getElementById('segments-list');
      container.innerHTML = '';
      units.forEach(u => {
        const card = document.createElement('div');
        card.className = 'segment-card';
        card.innerHTML = `
          <div class="segment-header">
            <span class="char-badge">${u.character}</span>
            <span style="font-size:12px; color:var(--text-muted);">Đoạn #${u.id + 1}</span>
          </div>
          <div class="segment-text">${u.text}</div>
        `;
        container.appendChild(card);
      });
    }

    // 3. Analyze Emotions with LLM
    document.getElementById('btn-analyze').addEventListener('click', async () => {
      const btn = document.getElementById('btn-analyze');
      btn.disabled = true;
      btn.innerText = '⏳ Đang phân tích cảm xúc qua LLM...';

      try {
        const res = await fetch('/api/analyze_emotions', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({units: currentUnits})
        });
        const data = await res.json();
        currentSegments = data.segments;

        renderEditableSegments(currentSegments);
        document.getElementById('btn-synthesize').style.display = 'flex';
      } catch (e) {
        alert('Lỗi phân tích cảm xúc: ' + e);
      } finally {
        btn.disabled = false;
        btn.innerText = '⚡ Phân Tích Cảm Xúc (Qwen2.5-0.5B-Emotion)';
      }
    });

    function renderEditableSegments(segments) {
      const container = document.getElementById('segments-list');
      container.innerHTML = '';
      const emotions = ['neutral', 'happy', 'sad', 'angry', 'fear', 'disgust', 'surprise'];

      segments.forEach((seg, i) => {
        const card = document.createElement('div');
        card.className = 'segment-card';
        card.id = `seg-card-${i}`;

        card.innerHTML = `
          <div class="segment-header">
            <span class="char-badge">${seg.character}</span>
            <div style="display:flex; align-items:center; gap:8px;">
              <label style="font-size:11px;">Cảm xúc:</label>
              <select class="emo-select" data-idx="${i}" onchange="updateSegmentEmotion(${i}, this.value)">
                ${emotions.map(e => `<option value="${e}" ${e === seg.emotion ? 'selected' : ''}>${e}</option>`).join('')}
              </select>
            </div>
          </div>
          <textarea class="segment-text-edit" title="Bạn có thể chỉnh sửa lời thoại trực tiếp trước khi tổng hợp" oninput="updateSegmentText(${i}, this.value)">${seg.text}</textarea>
          <div class="slider-row">
            <span>Cường độ:</span>
            <input type="range" min="0" max="1" step="0.05" value="${seg.intensity}" oninput="updateSegmentIntensity(${i}, this.value)">
            <span id="intensity-val-${i}" style="font-family:'JetBrains Mono'; width:32px;">${Number(seg.intensity).toFixed(2)}</span>
            <span style="margin-left:auto; font-size:11px; color:var(--accent-primary);">Nghỉ: ${seg.pause_after}s</span>
          </div>
        `;
        container.appendChild(card);
      });
    }

    window.updateSegmentEmotion = (idx, emo) => { currentSegments[idx].emotion = emo; };
    window.updateSegmentIntensity = (idx, val) => {
      currentSegments[idx].intensity = parseFloat(val);
      document.getElementById(`intensity-val-${idx}`).innerText = Number(val).toFixed(2);
    };
    window.updateSegmentText = (idx, txt) => {
      currentSegments[idx].text = txt;
    };

    // 4. Synthesize Full Audiobook
    document.getElementById('btn-synthesize').addEventListener('click', async () => {
      const btn = document.getElementById('btn-synthesize');
      btn.disabled = true;
      btn.innerText = '🎙️ Đang tổng hợp giọng nói VieNeu...';

      // Gather voice map
      const voiceMap = {};
      document.querySelectorAll('#voice-mapping-list select').forEach(sel => {
        voiceMap[sel.dataset.char] = sel.value;
      });

      const pKey = document.getElementById('preset-select').value;
      const title = (presetsData[pKey] && presetsData[pKey].title) || 'Audiobook_Custom';
      const modeSel = document.getElementById('expressive-mode-select');
      const expressiveMode = modeSel ? modeSel.value : 'high_drama';

      try {
        const res = await fetch('/api/synthesize', {
          method: 'POST',
          headers: {'Content-Type': 'application/json'},
          body: JSON.stringify({
            segments: currentSegments,
            voice_map: voiceMap,
            title: title,
            expressive_mode: expressiveMode
          })
        });
        const data = await res.json();

        // Update player
        const playerArea = document.getElementById('player-area');
        playerArea.style.display = 'flex';

        const audio = document.getElementById('master-audio');
        audio.src = data.wav_url;
        audio.play();

        document.getElementById('stat-duration').innerText = `Thời lượng: ${data.duration_s.toFixed(1)}s`;
        document.getElementById('stat-gen-time').innerText = `Thời gian sinh: ${data.gen_time_s.toFixed(1)}s`;
        document.getElementById('stat-rtf').innerText = `RTF: ${data.rtf.toFixed(2)}x`;

        // Sync timeline playback
        audio.ontimeupdate = () => {
          const t = audio.currentTime;
          data.timeline.timeline.forEach((item, idx) => {
            const card = document.getElementById(`seg-card-${idx}`);
            if (card) {
              if (t >= item.start_time_s && t <= item.end_time_s) {
                card.classList.add('active');
              } else {
                card.classList.remove('active');
              }
            }
          });
        };
      } catch (e) {
        alert('Lỗi khi tổng hợp âm thanh: ' + e);
      } finally {
        btn.disabled = false;
        btn.innerText = '🎙️ Tổng Hợp Sách Nói';
      }
    });
  </script>
</body>
</html>
"""
    return HTMLResponse(content=html_content)


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("KHỞI CHẠY VIENEU-TTS EMOTIONAL AUDIOBOOK STUDIO (FASTAPI)")
    print("Địa chỉ truy cập Web UI: http://127.0.0.1:8080")
    print("=" * 70)
    uvicorn.run(app, host="127.0.0.1", port=8080, log_level="info")
