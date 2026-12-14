"use strict";

const TARGET_SR = 16000;
const MAX_SECONDS = 10;
const micBtn = document.getElementById("micBtn");
const micLabel = document.getElementById("micLabel");
const recStatus = document.getElementById("recStatus");
const recMeterFill = document.getElementById("recMeterFill");
const audioLevelFill = document.getElementById("audioLevelFill");
const textInput = document.getElementById("textInput");
const textBtn = document.getElementById("textBtn");
const resultStatus = document.getElementById("resultStatus");
const history = [];
const seenEvents = new Set();
const ignoredEvents = new Set();

let audioCtx = null, stream = null, processor = null, source = null;
let chunks = [], recording = false, processing = false, recordRequested = false;
let inputSr = 48000, recordTimer = null, recordStartedAt = 0;
let currentM5View = "living_room", spaceHolding = false;
let demoRunning = false, demoTimer = null, demoStep = 0;
let activeHomeView = "floorplan";
let lastFloorplanKey = "";
let roomRejectFlash = { room: "", msg: "", until: 0 };

const AUTO_DEMO_SCRIPT = [
  "返到屋企",
  "卧室冷气较低两度",
  "书房风扇风大啲",
  "观影模式",
  "今日天气真系好好",
  "离家模式",
];

const FINE_ACTIONS = {
  light: ["dimmer", "brighter", "调暗", "调亮"],
  ac: ["temp_down", "temp_up", "降温", "升温"],
  fan: ["speed_down", "speed_up", "减速", "加速"],
  tv: ["volume_down", "volume_up", "音量-", "音量+"],
};

function notifyM5Status(tag, text) {
  fetch("/api/m5/notify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tag, text }),
  }).catch(() => {});
}

const statusLabels = {
  executed: "执行成功", failed: "执行失败", needs_confirmation: "待确认 · 未执行",
  unsupported: "非核心命令 · 未执行", rejected: "未识别 · 未执行",
};

function setControlsDisabled(disabled) {
  textInput.disabled = disabled;
  textBtn.disabled = disabled;
  micBtn.disabled = disabled;
  document.querySelectorAll("[data-text], [data-audio-id]").forEach(btn => { btn.disabled = disabled; });
}

function encodeWav(samples, sr) {
  const buf = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buf);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE"); writeStr(12, "fmt ");
  view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, sr, true); view.setUint32(28, sr * 2, true);
  view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  writeStr(36, "data"); view.setUint32(40, samples.length * 2, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++, off += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buf], { type: "audio/wav" });
}

function downsample(buffer, fromSr, toSr) {
  if (fromSr === toSr) return buffer;
  const ratio = fromSr / toSr;
  const len = Math.floor(buffer.length / ratio);
  const out = new Float32Array(len);
  for (let i = 0; i < len; i++) {
    const idx = i * ratio, lo = Math.floor(idx), hi = Math.min(lo + 1, buffer.length - 1);
    out[i] = buffer[lo] + (buffer[hi] - buffer[lo]) * (idx - lo);
  }
  return out;
}

function updateRecordingUI() {
  const seconds = recording ? (performance.now() - recordStartedAt) / 1000 : 0;
  recStatus.textContent = recording
    ? `正在聆听 · ${seconds.toFixed(1)} / ${MAX_SECONDS} 秒，松开结束`
    : "最长 10 秒 · 松开结束";
  recMeterFill.style.width = `${Math.min(100, seconds / MAX_SECONDS * 100)}%`;
}

async function startRecording() {
  if (recording || processing || recordRequested) return;
  recordRequested = true;
  processing = true;
  micLabel.textContent = "连接麦克风…";
  recStatus.textContent = "请允许浏览器使用麦克风";
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true },
    });
    if (!recordRequested) {
      stream.getTracks().forEach(t => t.stop());
      stream = null;
      processing = false;
      micLabel.textContent = "按住说话";
      recStatus.textContent = "最长 10 秒 · 松开结束";
      return;
    }
    audioCtx = new AudioContext();
    inputSr = audioCtx.sampleRate;
    source = audioCtx.createMediaStreamSource(stream);
    processor = audioCtx.createScriptProcessor(4096, 1, 1);
    chunks = [];
    processor.onaudioprocess = (e) => {
      const data = e.inputBuffer.getChannelData(0);
      chunks.push(new Float32Array(data));
      if (audioLevelFill) {
        let sum = 0;
        for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
        const rms = Math.sqrt(sum / data.length);
        const pct = Math.min(100, Math.round(rms * 550));
        audioLevelFill.style.width = `${pct}%`;
      }
      const total = chunks.reduce((n, c) => n + c.length, 0);
      if (total / inputSr >= MAX_SECONDS) stopRecording();
    };
    source.connect(processor);
    processor.connect(audioCtx.destination);
    recording = true;
    processing = false;
    recordStartedAt = performance.now();
    micBtn.classList.add("recording");
    micBtn.setAttribute("aria-pressed", "true");
    micBtn.setAttribute("aria-label", "结束录音");
    micLabel.textContent = "正在录音";
    setControlsDisabled(true);
    micBtn.disabled = false;
    notifyM5Status("listen", "正在聆听...");
    updateRecordingUI();
    recordTimer = setInterval(updateRecordingUI, 100);
  } catch (err) {
    recordRequested = false;
    processing = false;
    micLabel.textContent = "按住说话";
    recStatus.textContent = "无法访问麦克风，请检查浏览器权限";
    console.error(err);
  }
}

async function stopRecording() {
  recordRequested = false;
  if (!recording) return;
  recording = false;
  clearInterval(recordTimer);
  processor.disconnect(); source.disconnect();
  stream.getTracks().forEach(t => t.stop());
  await audioCtx.close();
  micBtn.classList.remove("recording");
  micBtn.setAttribute("aria-pressed", "false");
  micBtn.setAttribute("aria-label", "开始录音");
  micLabel.textContent = "识别中…";
  recStatus.textContent = "正在本地识别…";
  if (audioLevelFill) audioLevelFill.style.width = "0%";
  recMeterFill.style.width = "0%";
  setControlsDisabled(true);

  const total = chunks.reduce((n, c) => n + c.length, 0);
  const merged = new Float32Array(total);
  let off = 0;
  for (const c of chunks) { merged.set(c, off); off += c.length; }
  const samples = downsample(merged, inputSr, TARGET_SR)
    .subarray(0, TARGET_SR * MAX_SECONDS);
  chunks = [];
  if (samples.length < TARGET_SR / 10) {
    micLabel.textContent = "按住说话";
    recStatus.textContent = "录音太短，请再说一次";
    notifyM5Status("warn", "录音太短，请再说一次");
    setControlsDisabled(false);
    return;
  }
  notifyM5Status("busy", "本地识别中...");
  const form = new FormData();
  form.append("audio", encodeWav(samples, TARGET_SR), "command.wav");
  try {
    const resp = await fetch("/api/recognize", { method: "POST", body: form });
    const result = await resp.json();
    if (!resp.ok) throw new Error(result.error || "识别请求失败");
    renderResult(result, "语音输入", result.event_id);
  } catch (err) {
    renderError(err.message);
  } finally {
    micLabel.textContent = "按住说话";
    setControlsDisabled(false);
  }
}

micBtn.addEventListener("pointerdown", (e) => {
  if (e.button !== 0 || processing) return;
  e.preventDefault();
  micBtn.setPointerCapture(e.pointerId);
  startRecording();
});
micBtn.addEventListener("pointerup", () => stopRecording());
micBtn.addEventListener("pointercancel", () => stopRecording());
micBtn.addEventListener("click", (e) => {
  if (e.detail === 0) recording ? stopRecording() : startRecording();
});

window.addEventListener("keydown", (e) => {
  if (e.code !== "Space" || e.repeat || spaceHolding) return;
  const tag = (document.activeElement && document.activeElement.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "BUTTON") return;
  e.preventDefault();
  spaceHolding = true;
  startRecording();
});
window.addEventListener("keyup", (e) => {
  if (e.code !== "Space" || !spaceHolding) return;
  e.preventDefault();
  spaceHolding = false;
  stopRecording();
});

document.getElementById("textForm").addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = textInput.value.trim();
  if (!text || processing) return;
  processing = true;
  setControlsDisabled(true);
  resultStatus.dataset.status = "working";
  resultStatus.textContent = "正在解析";
  try {
    const resp = await fetch("/api/text", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const result = await resp.json();
    if (!resp.ok) throw new Error(result.error || "解析请求失败");
    renderResult(result, "文本调试", result.event_id);
  } catch (err) {
    renderError(err.message);
  } finally {
    processing = false;
    setControlsDisabled(false);
  }
});

document.querySelectorAll("[data-text]").forEach(btn => {
  btn.addEventListener("click", () => {
    textInput.value = btn.dataset.text;
    document.getElementById("textForm").requestSubmit();
  });
});

function renderResult(r, sourceLabel, eventId) {
  document.getElementById("rawText").textContent = r.raw_text || "（空）";
  document.getElementById("normText").textContent = r.normalized_text || "—";
  document.getElementById("cmdJson").textContent = r.command ? JSON.stringify(r.command, null, 2) : "—";
  const fb = document.getElementById("feedback");
  fb.textContent = r.feedback || r.error || "—";
  const status = r.status || "rejected";
  fb.className = "value-box feedback " + (status === "executed" ? "ok" : status === "failed" ? "err" : "warn");
  resultStatus.dataset.status = status;
  resultStatus.textContent = statusLabels[status] || "未执行";
  const t = r.timings_ms || {};
  document.getElementById("timings").textContent = Object.entries(t)
    .map(([k, v]) => {
      if (k === "audio_s") return `音频: ${typeof v === "number" ? v.toFixed(2) : v}s`;
      return `${k}: ${typeof v === "number" ? v.toFixed(1) : v}ms`;
    }).join(" · ") || "—";
  recStatus.textContent = statusLabels[status] || "未执行";
  if (eventId) seenEvents.add(eventId);
  if (status === "failed" && r.command && r.command.room && r.feedback) {
    roomRejectFlash = { room: r.command.room, msg: r.feedback, until: Date.now() + 3600 };
    lastFloorplanKey = "";
  }
  addHistory(r.raw_text || "语音指令", status, sourceLabel, eventId);
  refreshState();
}

function renderError(message) {
  const fb = document.getElementById("feedback");
  fb.textContent = message;
  fb.className = "value-box feedback err";
  resultStatus.dataset.status = "error";
  resultStatus.textContent = "请求失败";
  recStatus.textContent = "请求失败，请重试";
}

function addHistory(text, status, sourceLabel, eventId, annotation) {
  if (eventId && history.some(item => item.eventId === eventId)) return;
  history.unshift({ text, status, sourceLabel, eventId, annotation, time: new Date() });
  if (history.length > 8) history.pop();
  renderHistory();
}

function renderHistory() {
  const list = document.getElementById("historyList");
  list.textContent = "";
  if (!history.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "识别结果会显示在这里";
    list.appendChild(empty);
    return;
  }
  history.forEach(item => {
    const row = document.createElement("div");
    row.className = "history-item";
    const top = document.createElement("div");
    top.className = "history-top";
    const text = document.createElement("span");
    text.className = "history-text";
    text.textContent = item.text;
    text.title = item.text;
    const time = document.createElement("span");
    time.className = "history-time";
    time.textContent = item.time.toLocaleTimeString("zh-CN", { hour12: false });
    top.append(text, time);
    const meta = document.createElement("div");
    meta.className = "history-meta";
    const source = document.createElement("span");
    source.textContent = item.sourceLabel;
    const status = document.createElement("span");
    status.textContent = statusLabels[item.status] || "未执行";
    if (item.annotation === "correct") status.textContent += " · 已标注正确";
    if (item.annotation === "incorrect") status.textContent += " · 已标注有误";
    status.className = item.status === "executed" ? "executed" : item.status === "failed" ? "failed" : "warn";
    meta.append(source, status);
    row.append(top, meta);
    list.appendChild(row);
  });
}

document.getElementById("clearHistoryBtn").addEventListener("click", () => {
  history.forEach(item => { if (item.eventId) ignoredEvents.add(item.eventId); });
  history.length = 0;
  renderHistory();
});

const DEV_LABELS = { light: "灯", ac: "空调", tv: "电视", curtain: "窗帘", fan: "风扇", gas_stove: "煤气灶", socket: "插座" };
const ROOM_LABELS = { living_room: "客厅", bedroom: "卧室", study: "书房", kitchen: "厨房", bathroom: "浴室" };
const ROOM_ORDER = ["living_room", "bedroom", "study", "kitchen", "bathroom"];
const DEV_ORDER = ["light", "ac", "tv", "curtain", "fan", "gas_stove", "socket"];

function devStatus(dev, s) {
  if (!s) return "—";
  if (dev === "curtain") return s.open ? "已开" : "已关";
  if (dev === "gas_stove") {
    if (!s.on) return "已关阀";
    if (s.alert) return `⚠️ 未关火 ${s.elapsed_s || 0}s`;
    return `明火 · ${s.elapsed_s || 0}s`;
  }
  if (!s.on) return "关";
  if (dev === "light") return `开 · ${s.brightness}%`;
  if (dev === "ac") return `开 · ${s.temp}°C`;
  if (dev === "tv") return `开 · CH${s.channel} · 音${s.volume}`;
  if (dev === "fan") return `开 · ${s.speed}档`;
  return "开";
}

function escapeXml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderAlerts(alerts) {
  const banner = document.getElementById("gasAlertBanner");
  if (!banner) return;
  const gas = (alerts || []).find(a => a.type === "gas_stove");
  if (!gas) {
    banner.hidden = true;
    return;
  }
  document.getElementById("gasAlertTitle").textContent = gas.title || "煤气灶远程关闭提醒";
  document.getElementById("gasAlertMsg").textContent = gas.message || "检测到厨房煤气灶仍未关闭，请及时远程关闭安全阀。";
  banner.hidden = false;
}

function renderFloorplan(state, alerts) {
  const wrap = document.getElementById("floorplanWrap");
  if (!wrap) return;
  const now = Date.now();
  const flashActive = roomRejectFlash.until > now ? roomRejectFlash : null;
  const fpKey = JSON.stringify({ state, alerts, currentM5View, flash: flashActive ? flashActive.room + flashActive.msg : "" });
  if (fpKey === lastFloorplanKey) return;
  lastFloorplanKey = fpKey;

  const st = state || {};
  const lr = st.living_room || {};
  const br = st.bedroom || {};
  const sy = st.study || {};
  const kt = st.kitchen || {};
  const bt = st.bathroom || {};
  const gas = kt.gas_stove || {};
  const gasAlert = Boolean(gas.on && gas.alert);

  const chip = (room, dev, x, y, w, h, s) => {
    if (!s) return "";
    const active = dev === "curtain" ? Boolean(s.open) : Boolean(s.on);
    const label = DEV_LABELS[dev] || dev;
    const val = devStatus(dev, s);
    let fill = "#131c26", stroke = "#283645", titleCol = "#a7b6c4", valCol = "#6f8091", dotCol = "#435364";
    if (active) {
      if (dev === "light") { fill = "#2d2412"; stroke = "#d69e2e"; titleCol = "#fff3cf"; valCol = "#f6d365"; dotCol = "#f6d365"; }
      else if (dev === "ac") { fill = "#112738"; stroke = "#38bdf8"; titleCol = "#e0f4ff"; valCol = "#7dd3fc"; dotCol = "#38bdf8"; }
      else if (dev === "tv") { fill = "#1e1b38"; stroke = "#818cf8"; titleCol = "#e8e7ff"; valCol = "#a5b4fc"; dotCol = "#818cf8"; }
      else if (dev === "curtain") { fill = "#122b29"; stroke = "#2dd4bf"; titleCol = "#d9faf5"; valCol = "#5eead4"; dotCol = "#2dd4bf"; }
      else if (dev === "fan") { fill = "#132c1f"; stroke = "#4ade80"; titleCol = "#dcfce7"; valCol = "#86efac"; dotCol = "#4ade80"; }
      else if (dev === "socket") { fill = "#2b1d17"; stroke = "#fb923c"; titleCol = "#ffedd5"; valCol = "#fdba74"; dotCol = "#fb923c"; }
    }
    let extra = "";
    if (dev === "fan") {
      const spCls = active ? (s.speed >= 2 ? "spinning fast" : "spinning") : "";
      const cx = x + w - 16, cy = y + h / 2;
      extra = `<g class="fp-fan-rotor ${spCls}" transform="translate(${cx},${cy})">
        <circle r="2.2" fill="${dotCol}"/>
        <path d="M0,-2 C3,-6 5,-6 2,-1 M2,0 C6,3 6,5 1,2 M0,2 C-3,6 -5,6 -2,1 M-2,0 C-6,-3 -6,-5 -1,-2" stroke="${dotCol}" stroke-width="1.3" fill="none" stroke-linecap="round"/>
      </g>`;
    } else if (dev === "ac" && active) {
      const wx = x + w - 26, wy = y + h - 8;
      extra = `<g class="fp-ac-wave" stroke="#7dd3fc" stroke-width="1.2" fill="none" stroke-linecap="round">
        <path d="M${wx},${wy - 5} q4,3 0,6 M${wx + 6},${wy - 5} q4,3 0,6 M${wx + 12},${wy - 5} q4,3 0,6"/>
      </g>`;
    } else {
      extra = `<circle cx="${x + w - 12}" cy="${y + 13}" r="3.4" fill="${dotCol}"/>`;
    }
    const valShort = val.length > 13 ? val.slice(0, 12) + "…" : val;
    return `<g class="fp-dev" data-fp-room="${room}" data-fp-dev="${dev}" role="button" tabindex="0">
      <title>点击切换${ROOM_LABELS[room]}${label}</title>
      <rect class="fp-chip-bg" x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${fill}" stroke="${stroke}" stroke-width="1.15"/>
      <text x="${x + 10}" y="${y + 16}" fill="${titleCol}" font-size="11.5" font-weight="600">${label}</text>
      <text x="${x + 10}" y="${y + h - 9}" fill="${valCol}" font-size="10.2" font-family="Consolas, 'Microsoft YaHei', sans-serif">${escapeXml(valShort)}</text>
      ${extra}
    </g>`;
  };

  const gasWidget = () => {
    const x = 678, y = 56, w = 212, h = 68;
    const on = Boolean(gas.on);
    const fill = gasAlert ? "#361414" : (on ? "#2e1c11" : "#131c26");
    const stroke = gasAlert ? "#ff6b6b" : (on ? "#f59e0b" : "#2b3948");
    const titleCol = gasAlert ? "#ffd6d2" : (on ? "#ffedd5" : "#a7b6c4");
    const subCol = gasAlert ? "#ff8a80" : (on ? "#fbbf24" : "#6f8091");
    const subTxt = !on ? "安全阀已关闭 · 点此模拟点火" : (gasAlert ? `⚠️ 未关火 ${gas.elapsed_s || 0}s · 点此远程关阀` : `明火监测中 ${gas.elapsed_s || 0}s · 15s提醒`);
    const flames = on ? `
      <g class="fp-flame">
        <path d="M${x + 27},${y + 39} c-5,-8 -1,-16 3,-20 c2,5 7,8 5,15 c-1,3 -4,5 -8,5 z" fill="${gasAlert ? "#ff5252" : "#f97316"}"/>
        <path d="M${x + 28},${y + 38} c-2,-4 0,-9 2,-11 c1,3 3,5 2,8 c-1,2 -2,3 -4,3 z" fill="#fde047"/>
      </g>
      <g class="fp-flame">
        <path d="M${x + 58},${y + 39} c-5,-8 -1,-16 3,-20 c2,5 7,8 5,15 c-1,3 -4,5 -8,5 z" fill="${gasAlert ? "#ff5252" : "#f97316"}"/>
        <path d="M${x + 59},${y + 38} c-2,-4 0,-9 2,-11 c1,3 3,5 2,8 c-1,2 -2,3 -4,3 z" fill="#fde047"/>
      </g>` : "";
    return `<g class="fp-dev" data-fp-room="kitchen" data-fp-dev="gas_stove" role="button" tabindex="0">
      <title>${on ? "点击远程关闭厨房煤气灶安全阀" : "点击模拟厨房煤气灶手动点火"}</title>
      <rect class="fp-chip-bg" x="${x}" y="${y}" width="${w}" height="${h}" rx="7" fill="${fill}" stroke="${stroke}" stroke-width="${gasAlert ? 1.8 : 1.2}"/>
      <circle cx="${x + 29}" cy="${y + 34}" r="12" fill="#0d131a" stroke="${on ? stroke : "#334155"}" stroke-width="1.4" stroke-dasharray="4 2"/>
      <circle cx="${x + 60}" cy="${y + 34}" r="12" fill="#0d131a" stroke="${on ? stroke : "#334155"}" stroke-width="1.4" stroke-dasharray="4 2"/>
      ${flames}
      <text x="${x + 82}" y="${y + 26}" fill="${titleCol}" font-size="12" font-weight="700">煤气灶</text>
      <text x="${x + 82}" y="${y + 44}" fill="${subCol}" font-size="9.6">${escapeXml(subTxt)}</text>
      <text x="${x + 82}" y="${y + 59}" fill="#64748b" font-size="8.8">禁语音开火 · 远程关阀提醒</text>
    </g>`;
  };

  const lightGlow = (id, cx, cy, r, devState) => {
    if (!devState || !devState.on) return "";
    const op = (0.09 + 0.19 * ((devState.brightness || 60) / 100)).toFixed(2);
    return `<circle cx="${cx}" cy="${cy}" r="${r}" fill="url(#${id})" opacity="${op}" pointer-events="none"/>`;
  };

  const curtainBar = (x, y, w, isOpen) => {
    if (isOpen) {
      return `<g pointer-events="none">
        <line x1="${x}" y1="${y}" x2="${x + w}" y2="${y}" stroke="#2dd4bf" stroke-width="1.5" stroke-dasharray="3 3" opacity="0.55"/>
        <rect x="${x}" y="${y - 3}" width="18" height="6" rx="2" fill="#2dd4bf"/>
        <rect x="${x + w - 18}" y="${y - 3}" width="18" height="6" rx="2" fill="#2dd4bf"/>
      </g>`;
    }
    return `<rect x="${x}" y="${y - 3}" width="${w}" height="6" rx="2" fill="#334155" stroke="#475569" stroke-width="0.8" pointer-events="none"/>`;
  };

  const roomClass = (room, isAlert = false) => {
    const cls = ["fp-room-zone"];
    if (currentM5View === room) cls.push("m5-focus");
    if (isAlert) cls.push("room-alert");
    if (flashActive && flashActive.room === room) cls.push("room-reject");
    return cls.join(" ");
  };

  const m5Tag = (room, x, y) => currentM5View === room
    ? `<g pointer-events="none"><rect x="${x}" y="${y - 11}" width="28" height="15" rx="4" fill="#17312c" stroke="#3ea88d" stroke-width="0.8"/><text x="${x + 14}" y="${y}" text-anchor="middle" fill="#79d8bd" font-size="9" font-weight="700">M5</text></g>`
    : "";

  const rejectBubble = (room, x, y, w) => {
    if (!flashActive || flashActive.room !== room) return "";
    const shortMsg = flashActive.msg.length > 18 ? flashActive.msg.slice(0, 17) + "…" : flashActive.msg;
    return `<g pointer-events="none">
      <rect x="${x}" y="${y}" width="${w}" height="24" rx="5" fill="#3b1d1d" stroke="#ef8585" stroke-width="1"/>
      <text x="${x + w / 2}" y="${y + 15.5}" text-anchor="middle" fill="#ffd2cc" font-size="10" font-weight="600">${escapeXml(shortMsg)}</text>
    </g>`;
  };

  wrap.innerHTML = `<svg class="floorplan-svg" viewBox="0 0 920 420" xmlns="http://www.w3.org/2000/svg">
    <defs>
      <pattern id="fpGrid" width="24" height="24" patternUnits="userSpaceOnUse">
        <path d="M 24 0 L 0 0 0 24" fill="none" stroke="rgba(121,216,189,0.045)" stroke-width="1"/>
      </pattern>
      <radialGradient id="glowWarm" cx="50%" cy="50%" r="50%">
        <stop offset="0%" stop-color="#f6d365" stop-opacity="1"/>
        <stop offset="100%" stop-color="#f6d365" stop-opacity="0"/>
      </radialGradient>
    </defs>

    <rect x="0" y="0" width="920" height="420" rx="8" fill="url(#fpGrid)"/>
    <!-- 外墙轮廓 -->
    <rect x="12" y="12" width="896" height="396" rx="8" fill="none" stroke="#334354" stroke-width="2.5"/>

    <!-- 1. 客厅 living_room -->
    <g class="${roomClass("living_room")}" data-fp-select="living_room">
      <rect class="fp-room-bg fp-room-wall" x="16" y="16" width="358" height="388" rx="6" fill="#0f1720" stroke="#283746" stroke-width="1.3"/>
      ${lightGlow("glowWarm", 195, 200, 175, lr.light)}
      ${curtainBar(130, 17, 190, Boolean((lr.curtain || {}).open))}
      <!-- 建筑家具线稿：沙发 + 茶几 + 电视柜 -->
      <g stroke="#223140" stroke-width="1.1" fill="#121b25" pointer-events="none">
        <rect x="126" y="200" width="142" height="28" rx="5"/>
        <rect x="150" y="238" width="94" height="26" rx="4"/>
        <rect x="30" y="206" width="22" height="62" rx="3"/>
      </g>
      <text x="30" y="42" fill="#e2ecf2" font-size="13.5" font-weight="700" pointer-events="none">客厅</text>
      <text x="64" y="42" fill="#64748b" font-size="10" pointer-events="none">LIVING · 6 台</text>
      ${m5Tag("living_room", 330, 41)}
      ${chip("living_room", "light", 30, 62, 154, 44, lr.light)}
      ${chip("living_room", "ac", 200, 62, 160, 44, lr.ac)}
      ${chip("living_room", "tv", 30, 122, 154, 44, lr.tv)}
      ${chip("living_room", "curtain", 200, 122, 160, 44, lr.curtain)}
      ${chip("living_room", "fan", 30, 294, 154, 44, lr.fan)}
      ${chip("living_room", "socket", 200, 294, 160, 44, lr.socket)}
      ${rejectBubble("living_room", 48, 358, 294)}
    </g>

    <!-- 2. 卧室 bedroom -->
    <g class="${roomClass("bedroom")}" data-fp-select="bedroom">
      <rect class="fp-room-bg fp-room-wall" x="382" y="16" width="274" height="190" rx="6" fill="#0f1720" stroke="#283746" stroke-width="1.3"/>
      ${lightGlow("glowWarm", 519, 110, 125, br.light)}
      ${curtainBar(458, 17, 150, Boolean((br.curtain || {}).open))}
      <!-- 床位线稿 -->
      <g stroke="#223140" stroke-width="1.1" fill="#121b25" pointer-events="none">
        <rect x="524" y="150" width="118" height="42" rx="5"/>
        <rect x="530" y="156" width="24" height="12" rx="2"/>
        <rect x="558" y="156" width="24" height="12" rx="2"/>
        <text x="614" y="176" text-anchor="middle" fill="#475569" font-size="9">双人床</text>
      </g>
      <text x="396" y="40" fill="#e2ecf2" font-size="13.5" font-weight="700" pointer-events="none">卧室</text>
      <text x="430" y="40" fill="#64748b" font-size="10" pointer-events="none">BEDROOM · 5 台</text>
      ${m5Tag("bedroom", 614, 39)}
      ${chip("bedroom", "light", 396, 54, 118, 38, br.light)}
      ${chip("bedroom", "ac", 524, 54, 118, 38, br.ac)}
      ${chip("bedroom", "curtain", 396, 102, 118, 38, br.curtain)}
      ${chip("bedroom", "fan", 524, 102, 118, 38, br.fan)}
      ${chip("bedroom", "socket", 396, 150, 118, 42, br.socket)}
      ${rejectBubble("bedroom", 396, 168, 246)}
    </g>

    <!-- 3. 书房 study -->
    <g class="${roomClass("study")}" data-fp-select="study">
      <rect class="fp-room-bg fp-room-wall" x="382" y="214" width="274" height="190" rx="6" fill="#0f1720" stroke="#283746" stroke-width="1.3"/>
      ${lightGlow("glowWarm", 519, 309, 125, sy.light)}
      ${curtainBar(458, 403, 150, Boolean((sy.curtain || {}).open))}
      <!-- 书桌线稿 -->
      <g stroke="#223140" stroke-width="1.1" fill="#121b25" pointer-events="none">
        <rect x="524" y="348" width="118" height="42" rx="5"/>
        <rect x="546" y="354" width="44" height="6" rx="2"/>
        <text x="614" y="374" text-anchor="middle" fill="#475569" font-size="9">书桌区</text>
      </g>
      <text x="396" y="238" fill="#e2ecf2" font-size="13.5" font-weight="700" pointer-events="none">书房</text>
      <text x="430" y="238" fill="#64748b" font-size="10" pointer-events="none">STUDY · 5 台</text>
      ${m5Tag("study", 614, 237)}
      ${chip("study", "light", 396, 252, 118, 38, sy.light)}
      ${chip("study", "ac", 524, 252, 118, 38, sy.ac)}
      ${chip("study", "curtain", 396, 300, 118, 38, sy.curtain)}
      ${chip("study", "fan", 524, 300, 118, 38, sy.fan)}
      ${chip("study", "socket", 396, 348, 118, 42, sy.socket)}
      ${rejectBubble("study", 396, 366, 246)}
    </g>

    <!-- 4. 厨房 kitchen -->
    <g class="${roomClass("kitchen", gasAlert)}" data-fp-select="kitchen">
      <rect class="fp-room-bg fp-room-wall" x="664" y="16" width="240" height="190" rx="6" fill="#0f1720" stroke="#283746" stroke-width="1.3"/>
      ${lightGlow("glowWarm", 784, 110, 112, kt.light)}
      <text x="678" y="40" fill="#e2ecf2" font-size="13.5" font-weight="700" pointer-events="none">厨房</text>
      <text x="712" y="40" fill="#64748b" font-size="10" pointer-events="none">KITCHEN · 3 台</text>
      ${m5Tag("kitchen", 862, 39)}
      ${gasWidget()}
      ${chip("kitchen", "light", 678, 138, 100, 50, kt.light)}
      ${chip("kitchen", "socket", 790, 138, 100, 50, kt.socket)}
      ${rejectBubble("kitchen", 676, 168, 216)}
    </g>

    <!-- 5. 浴室 bathroom -->
    <g class="${roomClass("bathroom")}" data-fp-select="bathroom">
      <rect class="fp-room-bg fp-room-wall" x="664" y="214" width="240" height="190" rx="6" fill="#0f1720" stroke="#283746" stroke-width="1.3"/>
      ${lightGlow("glowWarm", 784, 309, 112, bt.light)}
      <!-- 干湿分离卫浴线稿 -->
      <g stroke="#223140" stroke-width="1.1" fill="#121b25" pointer-events="none">
        <rect x="678" y="254" width="112" height="62" rx="6"/>
        <circle cx="716" cy="285" r="14" fill="none" stroke="#2b3d4f" stroke-dasharray="3 2"/>
        <text x="756" y="288" text-anchor="middle" fill="#475569" font-size="9">淋浴区</text>
        <rect x="802" y="254" width="88" height="62" rx="6"/>
        <ellipse cx="846" cy="282" rx="22" ry="13" fill="none" stroke="#2b3d4f"/>
        <text x="846" y="308" text-anchor="middle" fill="#475569" font-size="8.5">洗手台</text>
      </g>
      <text x="678" y="238" fill="#e2ecf2" font-size="13.5" font-weight="700" pointer-events="none">浴室</text>
      <text x="712" y="238" fill="#64748b" font-size="10" pointer-events="none">BATHROOM · 2 台</text>
      ${m5Tag("bathroom", 862, 237)}
      ${chip("bathroom", "light", 678, 334, 100, 54, bt.light)}
      ${chip("bathroom", "socket", 790, 334, 100, 54, bt.socket)}
      ${rejectBubble("bathroom", 676, 366, 216)}
    </g>

    <!-- 建筑门洞虚线示意 -->
    <g stroke="#3e5266" stroke-width="1.2" stroke-dasharray="3 3" fill="none" pointer-events="none">
      <path d="M374,90 A20,20 0 0,1 394,110"/>
      <path d="M374,280 A20,20 0 0,1 394,300"/>
      <path d="M656,95 A18,18 0 0,1 674,113"/>
      <path d="M656,285 A18,18 0 0,1 674,303"/>
    </g>
  </svg>
  <div class="fp-legend">
    <div class="fp-legend-items">
      <span><i style="background:#f6d365"></i>灯光亮度光晕</span>
      <span><i style="background:#38bdf8"></i>空调制冷</span>
      <span><i style="background:#2dd4bf"></i>窗帘开合</span>
      <span><i style="background:#f97316"></i>煤气灶明火 / 远程关阀提醒</span>
      <span><i style="background:#79d8bd"></i>M5 当前聚焦房间</span>
    </div>
    <span>点击房间空白区切换 M5 焦点 · 点击任意设备直接开关</span>
  </div>`;

  wrap.querySelectorAll("[data-fp-dev]").forEach(el => {
    el.addEventListener("click", (ev) => {
      ev.stopPropagation();
      sendDeviceAction(el.dataset.fpRoom, el.dataset.fpDev, "toggle");
    });
  });
  wrap.querySelectorAll("[data-fp-select]").forEach(el => {
    el.addEventListener("click", () => {
      const r = el.dataset.fpSelect;
      switchM5View(r, ROOM_LABELS[r] || r);
    });
  });
}

function updateM5Chip(m5) {
  const el = document.getElementById("m5Status");
  if (!el || !m5) return;
  if (m5.current_view) currentM5View = m5.current_view;
  if (m5.connected) {
    if (m5.mic_state === "recording") {
      el.dataset.state = "rec";
      el.querySelector("span").textContent = "M5 手持收音中…";
      el.title = "M5StickS3 板载麦克风正在收音";
      recStatus.textContent = "M5StickS3 正在手持收音…";
    } else if (m5.mic_state === "uploading" || m5.mic_state === "processing") {
      el.dataset.state = "busy";
      el.querySelector("span").textContent = "M5 AI 识别中…";
      el.title = "SenseVoice 正在识别来自 M5StickS3 的粤语语音";
      recStatus.textContent = "正在识别来自 M5StickS3 的粤语…";
    } else {
      el.dataset.state = m5.last_sync_ok === false && m5.error ? "busy" : "ready";
      const bat = typeof m5.battery === "number" ? ` · ${m5.battery}%` : "";
      if (m5.transport === "wifi") {
        el.querySelector("span").textContent = `M5 Wi-Fi · ${m5.wifi_ip || "LAN"}${bat}`;
        el.title = `M5StickS3 无线局域网直连（RSSI ${m5.wifi_rssi ?? "—"} dBm）`;
      } else if (m5.transport === "wifi+usb") {
        el.querySelector("span").textContent = `M5 Wi-Fi+USB${bat}`;
        el.title = `Wi-Fi (${m5.wifi_ip}) + USB (${m5.port}) 双链路在线，可随时拔掉数据线`;
      } else {
        el.querySelector("span").textContent = `M5 USB · ${m5.port || "USB"}`;
        el.title = m5.error || "M5StickS3 USB 串口双向同步中（点「无线配网」可脱离数据线）";
      }
    }
  } else {
    el.dataset.state = "offline";
    el.querySelector("span").textContent = "M5 未连接";
    el.title = m5.error || "未检测到 M5StickS3（请插 USB 或连接同一局域网 Wi-Fi）";
  }
}

function updateTtsChip(enabled) {
  const btn = document.getElementById("ttsToggleBtn");
  if (!btn || typeof enabled !== "boolean") return;
  btn.dataset.state = enabled ? "ready" : "offline";
  btn.querySelector("span").textContent = enabled ? "语音播报 开" : "语音播报 关";
}

function formatEventSource(ev) {
  if (ev.source === "m5sticks3") return `M5StickS3 · ${ev.device_id || "USB"}`;
  if (ev.source === "web_voice") return "语音输入";
  if (ev.source === "demo_audio") return "粤语音频实跑";
  if (ev.source === "web_text") return "文本调试";
  if (ev.source === "web_panel") return "面板控制";
  return "电脑语音";
}

async function sendDeviceAction(room, dev, action = "toggle") {
  if (processing) return;
  stopAutoDemo();
  try {
    const resp = await fetch("/api/device", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ room, device: dev, action }),
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.error || "设备控制失败");
    if (data.m5) updateM5Chip(data.m5);
    if (data.result) renderResult(data.result, "面板控制", data.event_id);
  } catch (err) {
    renderError(err.message);
  }
}

async function switchM5View(view, label) {
  try {
    const resp = await fetch("/api/m5/view", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ view }),
    });
    const data = await resp.json();
    if (data.m5) updateM5Chip(data.m5);
    if (resp.ok) {
      currentM5View = view;
      if (label) recStatus.textContent = `M5 屏幕已切换至${label}`;
      refreshState();
    }
  } catch (e) { /* 静默 */ }
}

async function refreshState() {
  try {
    const resp = await fetch("/api/state");
    if (!resp.ok) return;
    const { state, alerts = [], events = [], cloud_connected, m5 } = await resp.json();
    if (m5) updateM5Chip(m5);
    renderAlerts(alerts);
    renderFloorplan(state, alerts);
    let latestRemote = null;
    for (const event of events) {
      if (seenEvents.has(event.event_id) || ignoredEvents.has(event.event_id)) continue;
      seenEvents.add(event.event_id);
      const source = formatEventSource(event);
      addHistory(event.raw_text || "语音指令", event.status, source, event.event_id, event.annotation);
      latestRemote = event;
    }
    if (latestRemote && !processing) {
      renderResult(latestRemote, formatEventSource(latestRemote), latestRemote.event_id);
    }
    if (cloud_connected) document.getElementById("serviceStatus").dataset.state = "ready";
    const grid = document.getElementById("stateGrid");
    grid.textContent = "";
    let activeCount = 0;
    const roomEntries = Object.entries(state || {}).sort(([a], [b]) => {
      const ia = ROOM_ORDER.indexOf(a), ib = ROOM_ORDER.indexOf(b);
      return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
    });
    for (const [room, devs] of roomEntries) {
      const card = document.createElement("div");
      const isFocused = currentM5View === room;
      card.className = "room-card" + (isFocused ? " room-m5-active" : "");

      const head = document.createElement("button");
      head.type = "button";
      head.className = "room-head";
      head.title = `点击切换 M5StickS3 显示${ROOM_LABELS[room] || room}`;
      head.addEventListener("click", () => switchM5View(room, ROOM_LABELS[room] || room));
      const headTitle = document.createElement("span");
      headTitle.className = "room-head-title";
      headTitle.textContent = ROOM_LABELS[room] || room;
      head.appendChild(headTitle);
      if (isFocused) {
        const badge = document.createElement("span");
        badge.className = "room-m5-badge";
        badge.textContent = "M5";
        head.appendChild(badge);
      }
      card.appendChild(head);

      const devEntries = Object.entries(devs || {}).sort(([a], [b]) => {
        const ia = DEV_ORDER.indexOf(a), ib = DEV_ORDER.indexOf(b);
        return (ia === -1 ? 99 : ia) - (ib === -1 ? 99 : ib);
      });
      for (const [dev, s] of devEntries) {
        const active = dev === "curtain" ? s.open : s.on;
        if (active) activeCount++;
        const row = document.createElement("div");
        row.className = "dev-row dev-btn";
        row.setAttribute("role", "button");
        row.tabIndex = 0;
        row.title = `点击切换${ROOM_LABELS[room] || room}${DEV_LABELS[dev] || dev}`;
        row.addEventListener("click", () => sendDeviceAction(room, dev, "toggle"));
        row.addEventListener("keydown", (ev) => {
          if (ev.key === "Enter") { ev.preventDefault(); sendDeviceAction(room, dev, "toggle"); }
        });
        const name = document.createElement("span");
        name.textContent = DEV_LABELS[dev] || dev;
        const right = document.createElement("span");
        right.className = "dev-right";
        const value = document.createElement("span");
        const isAlert = dev === "gas_stove" && Boolean(s.alert);
        value.className = "dev-state" + (isAlert ? " alert" : (active ? " on" : ""));
        value.textContent = devStatus(dev, s);
        right.appendChild(value);
        if (active && FINE_ACTIONS[dev]) {
          const [decAct, incAct, decTitle, incTitle] = FINE_ACTIONS[dev];
          const grp = document.createElement("span");
          grp.className = "dev-step-group";
          const mkBtn = (label, act, tip) => {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "dev-step";
            b.textContent = label;
            b.title = `${ROOM_LABELS[room] || room}${DEV_LABELS[dev] || dev}${tip}`;
            b.addEventListener("click", (ev) => {
              ev.stopPropagation();
              sendDeviceAction(room, dev, act);
            });
            return b;
          };
          grp.append(mkBtn("−", decAct, decTitle), mkBtn("+", incAct, incTitle));
          right.appendChild(grp);
        }
        row.append(name, right);
        card.appendChild(row);
      }
      grid.appendChild(card);
    }
    document.getElementById("activeCount").textContent = `${activeCount} 台运行`;
  } catch (e) {
    document.getElementById("activeCount").textContent = "状态未连接";
  }
}

function stopAutoDemo() {
  if (!demoRunning) return;
  demoRunning = false;
  clearTimeout(demoTimer);
  demoTimer = null;
  const btn = document.getElementById("autoDemoBtn");
  if (btn) {
    btn.classList.remove("running");
    btn.textContent = "自动演示";
  }
}

async function runAutoDemoStep() {
  if (!demoRunning) return;
  const btn = document.getElementById("autoDemoBtn");
  if (demoStep >= AUTO_DEMO_SCRIPT.length) {
    stopAutoDemo();
    recStatus.textContent = "自动演示已完成（6/6）";
    return;
  }
  const utterance = AUTO_DEMO_SCRIPT[demoStep];
  if (btn) btn.textContent = `停止演示 (${demoStep + 1}/${AUTO_DEMO_SCRIPT.length})`;
  textInput.value = utterance;
  try {
    const resp = await fetch("/api/text", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: utterance }),
    });
    const result = await resp.json();
    if (resp.ok) renderResult(result, "自动演示", result.event_id);
  } catch (err) {
    stopAutoDemo();
    renderError(err.message);
    return;
  }
  demoStep++;
  if (demoRunning) {
    demoTimer = setTimeout(runAutoDemoStep, 2600);
  }
}

document.getElementById("autoDemoBtn").addEventListener("click", () => {
  if (demoRunning) {
    stopAutoDemo();
    recStatus.textContent = "已停止自动演示";
    return;
  }
  demoRunning = true;
  demoStep = 0;
  const btn = document.getElementById("autoDemoBtn");
  btn.classList.add("running");
  runAutoDemoStep();
});

document.getElementById("ttsToggleBtn").addEventListener("click", async () => {
  try {
    const resp = await fetch("/api/tts", { method: "POST", headers: { "Content-Type": "application/json" }, body: "{}" });
    const data = await resp.json();
    if (resp.ok) updateTtsChip(data.tts_enabled);
  } catch (e) { /* 静默 */ }
});

document.getElementById("m5OverviewBtn").addEventListener("click", () => {
  switchM5View("overview", "全屋 5 房总览");
});

document.getElementById("m5ResyncBtn").addEventListener("click", async () => {
  const btn = document.getElementById("m5ResyncBtn");
  btn.disabled = true;
  try {
    const resp = await fetch("/api/m5/resync", { method: "POST" });
    const data = await resp.json();
    if (data.m5) updateM5Chip(data.m5);
    recStatus.textContent = resp.ok ? "已全量重同步到 M5StickS3" : (data.error || "M5 重同步失败");
  } catch (err) {
    renderError(err.message);
  } finally {
    btn.disabled = false;
  }
});

document.getElementById("resetBtn").addEventListener("click", async () => {
  const btn = document.getElementById("resetBtn");
  btn.disabled = true;
  try {
    const resp = await fetch("/api/reset", { method: "POST" });
    if (!resp.ok) throw new Error("重置失败");
    await refreshState();
  } catch (err) {
    renderError(err.message);
  } finally {
    btn.disabled = false;
  }
});

async function refreshHealth() {
  try {
    const resp = await fetch("/healthz");
    const data = await resp.json();
    const service = document.getElementById("serviceStatus");
    service.dataset.state = resp.ok ? "ready" : "offline";
    service.querySelector("span").textContent = resp.ok
      ? (data.cloud_connected ? "M5 云端在线" : "本地引擎在线") : "服务离线";
    const asr = document.getElementById("asrStatus");
    asr.dataset.state = data.asr_ready ? "ready" : "busy";
    asr.querySelector("span").textContent = data.asr_ready ? "ASR 已就绪" : "ASR 预热中";
    if (data.m5) updateM5Chip(data.m5);
    if (typeof data.tts_enabled === "boolean") updateTtsChip(data.tts_enabled);
  } catch (e) {
    document.getElementById("serviceStatus").dataset.state = "offline";
    document.getElementById("serviceStatus").querySelector("span").textContent = "服务离线";
    document.getElementById("asrStatus").dataset.state = "offline";
    document.getElementById("asrStatus").querySelector("span").textContent = "ASR 未连接";
  }
}

async function playAndRecognizeDemoAudio(sample) {
  if (processing) return;
  stopAutoDemo();
  processing = true;
  setControlsDisabled(true);
  resultStatus.dataset.status = "working";
  resultStatus.textContent = "音频识别中";
  recStatus.textContent = `正在播报并经 SenseVoice 识别：${sample.label}`;
  notifyM5Status("busy", "粤语音频识别中...");
  try {
    const audio = new Audio(sample.url);
    audio.play().catch(() => {});
  } catch (e) { /* 静默 */ }
  try {
    const resp = await fetch("/api/demo_audio", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: sample.id }),
    });
    const result = await resp.json();
    if (!resp.ok) throw new Error(result.error || "音频实跑失败");
    renderResult(result, "粤语音频实跑", result.event_id);
  } catch (err) {
    renderError(err.message);
  } finally {
    processing = false;
    setControlsDisabled(false);
  }
}

async function loadDemoAudioList() {
  const box = document.getElementById("demoAudioList");
  if (!box) return;
  try {
    const resp = await fetch("/api/demo_audio");
    if (!resp.ok) return;
    const { samples = [] } = await resp.json();
    box.textContent = "";
    samples.forEach(s => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.audioId = s.id;
      btn.textContent = `▶ ${s.label}`;
      btn.title = `播放粤语音频并送入本地 SenseVoice-Small 完整识别`;
      btn.addEventListener("click", () => playAndRecognizeDemoAudio(s));
      box.appendChild(btn);
    });
  } catch (e) { /* 静默 */ }
}

const stageModeBtn = document.getElementById("stageModeBtn");
function toggleStageMode(force) {
  const on = typeof force === "boolean" ? force : !document.body.classList.contains("stage-mode");
  document.body.classList.toggle("stage-mode", on);
  if (stageModeBtn) {
    stageModeBtn.querySelector("span").textContent = on ? "退出大屏" : "展台大屏";
  }
}
if (stageModeBtn) {
  stageModeBtn.addEventListener("click", () => toggleStageMode());
}
const wifiModal = document.getElementById("wifiModal");
const wifiConfigBtn = document.getElementById("wifiConfigBtn");
const wifiCloseBtn = document.getElementById("wifiCloseBtn");
const wifiForm = document.getElementById("wifiForm");
const wifiHostInput = document.getElementById("wifiHost");
const lanIpPills = document.getElementById("lanIpPills");
const wifiMsg = document.getElementById("wifiMsg");

async function openWifiModal() {
  if (!wifiModal) return;
  wifiModal.hidden = false;
  wifiMsg.textContent = "";
  wifiMsg.className = "wifi-msg";
  try {
    const resp = await fetch("/api/network");
    const data = await resp.json();
    const ips = data.lan_ips || [];
    if (ips.length && !wifiHostInput.value) wifiHostInput.value = ips[0];
    lanIpPills.textContent = "";
    ips.forEach(ip => {
      const b = document.createElement("button");
      b.type = "button";
      b.textContent = ip;
      b.addEventListener("click", () => { wifiHostInput.value = ip; });
      lanIpPills.appendChild(b);
    });
  } catch (e) { /* 静默 */ }
}

if (wifiConfigBtn) wifiConfigBtn.addEventListener("click", openWifiModal);
if (wifiCloseBtn) wifiCloseBtn.addEventListener("click", () => { wifiModal.hidden = true; });
if (wifiModal) {
  wifiModal.addEventListener("click", (e) => {
    if (e.target === wifiModal) wifiModal.hidden = true;
  });
}
if (wifiForm) {
  wifiForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    const btn = document.getElementById("wifiSaveBtn");
    btn.disabled = true;
    wifiMsg.className = "wifi-msg";
    wifiMsg.textContent = "正在写入 M5StickS3 Flash…";
    try {
      const resp = await fetch("/api/m5/wifi_config", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ssid: document.getElementById("wifiSsid").value.trim(),
          password: document.getElementById("wifiPass").value,
          host: wifiHostInput.value.trim(),
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) throw new Error(data.message || data.error || "配网失败");
      wifiMsg.className = "wifi-msg ok";
      wifiMsg.textContent = (data.message || "配网已写入") + " 待顶部状态变为 M5 Wi-Fi 后即可拔掉数据线！";
      if (data.m5) updateM5Chip(data.m5);
    } catch (err) {
      wifiMsg.className = "wifi-msg err";
      wifiMsg.textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  });
}

window.addEventListener("keydown", (e) => {
  if (e.key === "Escape") {
    if (wifiModal && !wifiModal.hidden) wifiModal.hidden = true;
    else if (document.body.classList.contains("stage-mode")) toggleStageMode(false);
  }
});

const viewFloorBtn = document.getElementById("viewFloorBtn");
const viewCardsBtn = document.getElementById("viewCardsBtn");
const floorplanWrapEl = document.getElementById("floorplanWrap");
const stateGridEl = document.getElementById("stateGrid");

function setHomeView(mode) {
  activeHomeView = mode === "cards" ? "cards" : "floorplan";
  if (floorplanWrapEl) floorplanWrapEl.hidden = (activeHomeView !== "floorplan");
  if (stateGridEl) stateGridEl.hidden = (activeHomeView !== "cards");
  if (viewFloorBtn) {
    viewFloorBtn.classList.toggle("active", activeHomeView === "floorplan");
    viewFloorBtn.setAttribute("aria-selected", String(activeHomeView === "floorplan"));
  }
  if (viewCardsBtn) {
    viewCardsBtn.classList.toggle("active", activeHomeView === "cards");
    viewCardsBtn.setAttribute("aria-selected", String(activeHomeView === "cards"));
  }
}
if (viewFloorBtn) viewFloorBtn.addEventListener("click", () => setHomeView("floorplan"));
if (viewCardsBtn) viewCardsBtn.addEventListener("click", () => setHomeView("cards"));

const simGasAlertBtn = document.getElementById("simGasAlertBtn");
if (simGasAlertBtn) {
  simGasAlertBtn.addEventListener("click", async () => {
    stopAutoDemo();
    try {
      const resp = await fetch("/api/gas_alert/simulate", { method: "POST" });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "告警模拟失败");
      if (data.m5) updateM5Chip(data.m5);
      if (data.alerts) renderAlerts(data.alerts);
      if (data.result) renderResult(data.result, "安全传感器", data.event_id);
      lastFloorplanKey = "";
      refreshState();
    } catch (err) {
      renderError(err.message);
    }
  });
}

const gasShutoffBtn = document.getElementById("gasShutoffBtn");
if (gasShutoffBtn) {
  gasShutoffBtn.addEventListener("click", () => sendDeviceAction("kitchen", "gas_stove", "turn_off"));
}

loadDemoAudioList();
setHomeView("floorplan");
refreshState();
refreshHealth();
setInterval(refreshState, 1200);
setInterval(refreshHealth, 3000);
