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
const ROOM_LABELS = { living_room: "客厅", bedroom: "卧室", study: "书房", kitchen: "厨房", bathroom: "浴室" };
const ROOM_ORDER = ["living_room", "bedroom", "study", "kitchen", "bathroom"];
const DEV_ORDER = ["light", "ac", "tv", "curtain", "fan", "socket"];

function devStatus(dev, s) {
  if (dev === "curtain") return s.open ? "已开" : "已关";
  if (!s.on) return "关";
  if (dev === "light") return `开 · ${s.brightness}%`;
  if (dev === "ac") return `开 · ${s.temp}°C`;
  if (dev === "tv") return `开 · CH${s.channel} · 音${s.volume}`;
  if (dev === "fan") return `开 · ${s.speed}档`;
  return "开";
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
    const { state, events = [], cloud_connected, m5 } = await resp.json();
    if (m5) updateM5Chip(m5);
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
        value.className = "dev-state" + (active ? " on" : "");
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

loadDemoAudioList();
refreshState();
refreshHealth();
setInterval(refreshState, 1200);
setInterval(refreshHealth, 3000);
