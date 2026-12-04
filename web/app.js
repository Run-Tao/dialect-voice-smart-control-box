"use strict";

const TARGET_SR = 16000;
const MAX_SECONDS = 10;
const micBtn = document.getElementById("micBtn");
const micLabel = document.getElementById("micLabel");
const recStatus = document.getElementById("recStatus");
const recMeterFill = document.getElementById("recMeterFill");
const textInput = document.getElementById("textInput");
const textBtn = document.getElementById("textBtn");
const resultStatus = document.getElementById("resultStatus");
const history = [];
const seenEvents = new Set();
const ignoredEvents = new Set();

let audioCtx = null, stream = null, processor = null, source = null;
let chunks = [], recording = false, processing = false, recordRequested = false;
let inputSr = 48000, recordTimer = null, recordStartedAt = 0;

const statusLabels = {
  executed: "执行成功", failed: "执行失败", needs_confirmation: "待确认 · 未执行",
  unsupported: "非核心命令 · 未执行", rejected: "未识别 · 未执行",
};

function setControlsDisabled(disabled) {
  textInput.disabled = disabled;
  textBtn.disabled = disabled;
  micBtn.disabled = disabled;
  document.querySelectorAll("[data-text]").forEach(btn => { btn.disabled = disabled; });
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
      chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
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
    setControlsDisabled(false);
    return;
  }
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
    .map(([k, v]) => `${k}: ${typeof v === "number" ? v.toFixed(1) : v}ms`).join(" · ") || "—";
  recStatus.textContent = statusLabels[status] || "未执行";
  if (eventId) seenEvents.add(eventId);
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

const DEV_LABELS = { light: "灯", ac: "空调", tv: "电视", curtain: "窗帘", fan: "风扇", socket: "插座" };
const ROOM_LABELS = { living_room: "客厅", bedroom: "卧室", kitchen: "厨房", bathroom: "浴室", study: "书房" };

function devStatus(dev, s) {
  if (dev === "curtain") return s.open ? "已开" : "已关";
  if (!s.on) return "关";
  if (dev === "light") return `开 · ${s.brightness}%`;
  if (dev === "ac") return `开 · ${s.temp}°C`;
  if (dev === "tv") return `开 · CH${s.channel} · 音${s.volume}`;
  if (dev === "fan") return `开 · ${s.speed}档`;
  return "开";
}

async function refreshState() {
  try {
    const resp = await fetch("/api/state");
    if (!resp.ok) return;
    const { state, events = [], cloud_connected } = await resp.json();
    let latestRemote = null;
    for (const event of events) {
      if (seenEvents.has(event.event_id) || ignoredEvents.has(event.event_id)) continue;
      seenEvents.add(event.event_id);
      const source = event.source === "m5sticks3"
        ? `M5StickS3 · ${event.device_id}` : "电脑语音";
      addHistory(event.raw_text || "语音指令", event.status, source, event.event_id, event.annotation);
      latestRemote = event;
    }
    if (latestRemote && !processing) {
      renderResult(latestRemote, latestRemote.source === "m5sticks3"
        ? `M5StickS3 · ${latestRemote.device_id}` : "电脑语音", latestRemote.event_id);
    }
    if (cloud_connected) document.getElementById("serviceStatus").dataset.state = "ready";
    const grid = document.getElementById("stateGrid");
    grid.textContent = "";
    let activeCount = 0;
    for (const [room, devs] of Object.entries(state || {})) {
      const card = document.createElement("div");
      card.className = "room-card";
      const title = document.createElement("h3");
      title.textContent = ROOM_LABELS[room] || room;
      card.appendChild(title);
      for (const [dev, s] of Object.entries(devs)) {
        const active = dev === "curtain" ? s.open : s.on;
        if (active) activeCount++;
        const row = document.createElement("div");
        row.className = "dev-row";
        const name = document.createElement("span");
        name.textContent = DEV_LABELS[dev] || dev;
        const value = document.createElement("span");
        value.className = "dev-state" + (active ? " on" : "");
        value.textContent = devStatus(dev, s);
        row.append(name, value);
        card.appendChild(row);
      }
      grid.appendChild(card);
    }
    document.getElementById("activeCount").textContent = `${activeCount} 台运行`;
  } catch (e) {
    document.getElementById("activeCount").textContent = "状态未连接";
  }
}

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
  } catch (e) {
    document.getElementById("serviceStatus").dataset.state = "offline";
    document.getElementById("serviceStatus").querySelector("span").textContent = "服务离线";
    document.getElementById("asrStatus").dataset.state = "offline";
    document.getElementById("asrStatus").querySelector("span").textContent = "ASR 未连接";
  }
}

refreshState();
refreshHealth();
setInterval(refreshState, 5000);
setInterval(refreshHealth, 5000);
