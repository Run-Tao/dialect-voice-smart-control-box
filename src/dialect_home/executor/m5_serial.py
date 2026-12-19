"""M5StickS3 串口同步执行器：包装虚拟家居模拟器，双向连接 M5StickS3 彩屏与板载麦克风。

对应固件：DialectVoice_Engineering/firmware/m5sticks3_smart_box (v0.8.0；兼容旧版显示/语音)
下行协议（PC -> M5）：
  HOME,<seq>,<room>,<device>,<action>,<val>,<feedback>\n -> ACK,<seq>,OK
    (无损同步支持 set_brightness / set_channel / set_volume / set_speed / set_temp)
  ROOM_OFF,<seq>,<room>,<feedback>\n                      -> ACK,<seq>,OK
  INFO,<seq>,<tag>,<text>\n                               -> ACK,<seq>,OK
  ROOM,<seq>,<room|overview>\n                            -> ACK,<seq>,OK
  RESET,<seq>[,<feedback>]\n                              -> ACK,<seq>,OK
上行语音协议（M5 长按 BtnA -> PC）：
  MIC_STATE,recording|idle
  MIC_START,<mic_seq>,<sample_rate>,<num_samples>
  MIC_CHUNK,<mic_seq>,<base64_pcm_s16le>
  MIC_END,<mic_seq>
触控上行：TOUCH_ACTION,<event_id>,<room>,<device>,<action>
校准/诊断下行：TOUCH_CAL,<seq> / TOUCH_STATUS,<seq>
"""
from __future__ import annotations

import base64
from collections import deque
import queue
import threading
import time
from typing import Callable, Optional

import numpy as np

from ..understand import Command
from .base import ExecResult
from .simulator import SimulatorExecutor


def _sanitize_field(text: str, max_chars: int = 48) -> str:
    clean = str(text or "").replace("\r", " ").replace("\n", " ").replace(",", "，").strip()
    return clean[:max_chars]


def detect_m5_port(preferred: str = "") -> Optional[str]:
    """自动查找已连接的 ESP32-S3 / M5StickS3 原生 USB 串口（VID 303A, PID 1001）。"""
    try:
        import serial.tools.list_ports as list_ports
    except ImportError:
        return preferred or None

    ports = list(list_ports.comports())
    if preferred and preferred.lower() != "auto":
        for p in ports:
            if p.device.upper() == preferred.upper():
                return p.device
    for p in ports:
        hwid = (p.hwid or "").upper()
        if "303A" in hwid and "1001" in hwid:
            return p.device
    for p in ports:
        hwid = (p.hwid or "").upper()
        if "303A" in hwid:
            return p.device
    return preferred if (preferred and preferred.lower() != "auto") else None


class M5StickS3SerialExecutor(SimulatorExecutor):
    """在本地维护 5 房间 × 6 设备虚拟家居状态，并同步推送至 M5StickS3 串口屏幕。"""

    def __init__(
        self,
        port: str = "auto",
        baudrate: int = 115200,
        timeout: float = 1.5,
        boot_wait: float = 1.8,
        rooms: list[str] | None = None,
        serial_factory=None,
    ):
        super().__init__(rooms=rooms)
        self.configured_port = port
        self.port: Optional[str] = None
        self.baudrate = int(baudrate)
        self.timeout = float(timeout)
        self.boot_wait = float(boot_wait)
        self._serial_factory = serial_factory
        self._ser = None
        self._seq = int(time.time() * 1000) & 0xFFFFFFFF
        self._has_connected_once = False
        self._needs_resync = False
        self._dirty_since_disconnect = False
        self._last_probe_at = 0.0
        self.current_view: str = "living_room"
        self.mic_state: str = "idle"
        self.reconnect_count = 0
        self.last_sync_ok: bool = False
        self.last_sync_error: str = ""
        self.last_reply: str = ""
        self._reply_queue: queue.Queue[str] = queue.Queue()
        self._reader_stop = threading.Event()
        self._reader_thread: Optional[threading.Thread] = None
        self._rx_mic: Optional[dict] = None
        self._on_mic_audio: Optional[Callable[[np.ndarray, int], None]] = None
        self._on_touch_action: Optional[Callable[[dict], None]] = None
        self._touch_seen = deque(maxlen=64)
        self._touch_dispatch_lock = threading.Lock()
        self._ensure_open()

    def set_mic_callback(self, callback: Optional[Callable[[np.ndarray, int], None]]) -> None:
        self._on_mic_audio = callback

    def set_touch_callback(self, callback: Optional[Callable[[dict], None]]) -> None:
        self._on_touch_action = callback

    def _dispatch_touch_action(self, callback: Callable[[dict], None], payload: dict) -> None:
        # Never execute inside the RX thread: execution waits for ACKs read by that thread.
        with self._touch_dispatch_lock:
            try:
                callback(payload)
            except Exception as exc:
                print(f"[m5_serial] 外屏触控回调异常: {exc}")

    def _start_reader_locked(self) -> None:
        if self._serial_factory is not None or self._ser is None:
            return
        if self._reader_thread is not None and self._reader_thread.is_alive():
            return
        self._reader_stop.clear()
        self._reader_thread = threading.Thread(
            target=self._reader_loop, name="m5-serial-rx", daemon=True
        )
        self._reader_thread.start()

    def _reader_loop(self) -> None:
        while not self._reader_stop.is_set():
            ser = self._ser
            if ser is None or not getattr(ser, "is_open", True):
                break
            try:
                raw = ser.readline()
            except Exception as exc:
                if not self._reader_stop.is_set():
                    self.last_sync_ok = False
                    self.last_sync_error = f"M5 串口读取中断: {exc}"
                    self.close()
                break
            if not raw:
                continue
            line = raw.decode("utf-8", errors="replace").strip()
            if line:
                self._handle_incoming_line(line)

    def _handle_incoming_line(self, line: str) -> None:
        if line.startswith("TOUCH_ACTION,"):
            parts = line.split(",")
            if len(parts) != 5 or not parts[1].isdigit():
                return
            event_id, room, device, action = parts[1:]
            if (room not in self.state or device not in self.state[room]
                    or action not in {"turn_on", "turn_off", "open", "close"}
                    or (device == "gas_stove" and action != "turn_off")):
                return
            if event_id in self._touch_seen or self._on_touch_action is None:
                return
            self._touch_seen.append(event_id)
            threading.Thread(target=self._dispatch_touch_action,
                             args=(self._on_touch_action, {"room": room, "device": device,
                                                          "action": action}),
                             name="m5-touch-action", daemon=True).start()
            return
        if line.startswith("TOUCH_RAW,"):
            return  # Diagnostic samples must not consume a pending command's ACK.
        if line.startswith("BOOT,"):
            self._touch_seen.clear()
        if line.startswith("MIC_STATE,"):
            parts = line.split(",", 1)
            self.mic_state = parts[1].strip() if len(parts) > 1 else "idle"
            return
        if line.startswith("MIC_START,"):
            parts = line.split(",")
            if len(parts) >= 4:
                try:
                    self._rx_mic = {
                        "seq": parts[1],
                        "sr": int(parts[2]),
                        "samples": int(parts[3]),
                        "buf": bytearray(),
                    }
                    self.mic_state = "uploading"
                except ValueError:
                    self._rx_mic = None
            return
        if line.startswith("MIC_CHUNK,"):
            if self._rx_mic is None:
                return
            parts = line.split(",", 2)
            if len(parts) == 3 and parts[1] == self._rx_mic["seq"]:
                try:
                    self._rx_mic["buf"].extend(base64.b64decode(parts[2]))
                except Exception:
                    pass
            return
        if line.startswith("MIC_END,"):
            parts = line.split(",", 1)
            rx = self._rx_mic
            self._rx_mic = None
            if rx is None or (len(parts) > 1 and parts[1] != rx["seq"]):
                self.mic_state = "idle"
                return
            raw_bytes = bytes(rx["buf"])
            n_bytes = (len(raw_bytes) // 2) * 2
            if n_bytes == 0:
                self.mic_state = "idle"
                return
            pcm = np.frombuffer(raw_bytes[:n_bytes], dtype="<i2").astype(np.float32) / 32768.0
            if len(pcm) > 0:
                pcm = pcm - float(np.mean(pcm))
            sr = int(rx["sr"])
            cb = self._on_mic_audio
            if cb is not None:
                self.mic_state = "processing"
                threading.Thread(
                    target=self._dispatch_mic_audio,
                    args=(cb, pcm, sr),
                    name="m5-mic-infer",
                    daemon=True,
                ).start()
            else:
                self.mic_state = "idle"
            return
        self._reply_queue.put(line)

    def _dispatch_mic_audio(self, cb: Callable[[np.ndarray, int], None],
                            pcm: np.ndarray, sr: int) -> None:
        try:
            cb(pcm, sr)
        except Exception as exc:
            print(f"[m5_serial] M5 语音回调异常: {exc}")
        finally:
            self.mic_state = "idle"

    def _next_seq(self) -> int:
        self._seq = (self._seq + 1) & 0xFFFFFFFF
        return self._seq

    def _ensure_open(self) -> bool:
        if self._ser is not None and getattr(self._ser, "is_open", True):
            return True
        target = self.configured_port
        if self._serial_factory is None:
            target = detect_m5_port(self.configured_port)
        if not target:
            self.last_sync_ok = False
            self.last_sync_error = "未检测到 M5StickS3 USB 串口"
            return False
        try:
            if self._serial_factory is not None:
                ser = self._serial_factory(target, self.baudrate, timeout=self.timeout)
            else:
                import serial

                ser = serial.Serial(target, self.baudrate, timeout=0.15)
            if self.boot_wait > 0 and self._serial_factory is None:
                time.sleep(self.boot_wait)
                ser.reset_input_buffer()
            self._ser = ser
            self.port = target
            self._touch_seen.clear()
            self.last_sync_error = ""
            self._start_reader_locked()
            if self._has_connected_once or self._dirty_since_disconnect:
                if self._has_connected_once:
                    self.reconnect_count += 1
                self._needs_resync = True
                self._dirty_since_disconnect = False
            self._has_connected_once = True
            return True
        except Exception as exc:
            self._ser = None
            self.last_sync_ok = False
            self.last_sync_error = f"串口打开失败({target}): {exc}"
            print(f"[m5_serial] {self.last_sync_error}")
            return False

    def _send_line(self, line: str, seq: int, *, allow_resync: bool = True) -> bool:
        if not self._ensure_open():
            return False
        if allow_resync and self._needs_resync:
            self._needs_resync = False
            self._resync_state_locked()
        try:
            use_queue = self._reader_thread is not None and self._reader_thread.is_alive()
            if use_queue:
                while True:
                    try:
                        self._reply_queue.get_nowait()
                    except queue.Empty:
                        break
            else:
                self._ser.reset_input_buffer()
            self._ser.write((line + "\n").encode("utf-8"))
            deadline = time.monotonic() + max(self.timeout, 0.2)
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if use_queue:
                    try:
                        reply = self._reply_queue.get(timeout=min(remaining, 0.25))
                    except queue.Empty:
                        continue
                else:
                    raw = self._ser.readline()
                    if not raw:
                        break
                    reply = raw.decode("utf-8", errors="replace").strip()
                if not reply or reply.startswith(("BOOT,", "STATE,")):
                    continue
                ok = reply.startswith(f"ACK,{seq},OK") or reply == "ACK,OK"
                self.last_reply = reply
                self.last_sync_ok = ok
                self.last_sync_error = "" if ok else f"M5 回复异常: {reply}"
                return ok
            self.last_sync_ok = False
            self.last_sync_error = "M5 串口等待 ACK 超时"
            return False
        except Exception as exc:
            self.last_sync_ok = False
            self.last_sync_error = f"M5 串口通信异常: {exc}"
            print(f"[m5_serial] {self.last_sync_error}")
            self.close()
            return False

    def execute(self, cmd: Command, action_spec: dict) -> ExecResult:
        with self._lock:
            res = self._execute_locked(cmd, action_spec)
            if res.ok:
                fb = _sanitize_field(res.message)
                if cmd.device == "scene":
                    self._needs_resync = False
                    self._dirty_since_disconnect = False
                    ok = True
                    if cmd.action == "away":
                        s0 = self._next_seq()
                        ok = self._send_line(f"RESET,{s0},{fb}", s0, allow_resync=False)
                        self.current_view = "overview"
                    else:
                        self._resync_state_locked()
                        target_view = {"home": "living_room", "movie": "living_room",
                                       "sleep": "bedroom"}.get(cmd.action, "overview")
                        sv = self._next_seq()
                        if self._send_line(f"ROOM,{sv},{target_view}", sv, allow_resync=False):
                            self.current_view = target_view
                        si = self._next_seq()
                        ok = self._send_line(f"INFO,{si},scene,{fb}", si, allow_resync=False)
                    if not ok:
                        self._dirty_since_disconnect = True
                    return res
                if cmd.device == "gas_stove":
                    tag = "warn" if cmd.action == "turn_on" else "ok"
                    s_info = self._next_seq()
                    if not self._send_line(f"INFO,{s_info},{tag},{fb}", s_info, allow_resync=False):
                        self._dirty_since_disconnect = True
                    return res
                seq = self._next_seq()
                if cmd.device == "all" and cmd.action == "turn_off":
                    if cmd.slots.get("scope") == "room":
                        line = f"ROOM_OFF,{seq},{cmd.room},{fb}"
                        self.current_view = cmd.room or self.current_view
                    else:
                        line = f"RESET,{seq},{fb}"
                else:
                    val = ""
                    if "temperature" in cmd.slots:
                        val = str(cmd.slots["temperature"])
                    elif "delta" in cmd.slots:
                        val = str(cmd.slots["delta"])
                    line = f"HOME,{seq},{cmd.room},{cmd.device},{cmd.action},{val},{fb}"
                    if cmd.room:
                        self.current_view = cmd.room
                if not self._send_line(line, seq):
                    self._dirty_since_disconnect = True
                if "煤气灶" in res.message and "未关闭" in res.message:
                    s_al = self._next_seq()
                    self._send_line(f"INFO,{s_al},err,提醒：厨房煤气灶未关闭，请及时关阀", s_al, allow_resync=False)
            return res

    def notify_info(self, tag: str, text: str) -> bool:
        with self._lock:
            seq = self._next_seq()
            msg = _sanitize_field(text)
            return self._send_line(f"INFO,{seq},{tag},{msg}", seq)

    def switch_room(self, room: str) -> bool:
        with self._lock:
            seq = self._next_seq()
            ok = self._send_line(f"ROOM,{seq},{room}", seq)
            if ok:
                self.current_view = room
            return ok

    def configure_wifi(self, ssid: str, password: str, host: str, port: int = 8000) -> tuple[bool, str]:
        """通过 USB 串口向 M5StickS3 写入 Wi-Fi 与 PC 局域网地址（持久化到 NVS Flash，免重新烧录）。"""
        ssid_clean = str(ssid or "").strip()
        host_clean = str(host or "").strip()
        if not ssid_clean or not host_clean:
            return False, "Wi-Fi 名称与电脑局域网 IP 不能为空"
        ssid_b64 = base64.b64encode(ssid_clean.encode("utf-8")).decode("ascii")
        pass_b64 = base64.b64encode(str(password or "").encode("utf-8")).decode("ascii")
        with self._lock:
            seq = self._next_seq()
            ok = self._send_line(
                f"WIFI_SET_B64,{seq},{ssid_b64},{pass_b64},{host_clean},{int(port)}",
                seq,
                allow_resync=False,
            )
            if ok:
                return True, f"已写入 M5StickS3（{ssid_clean} -> {host_clean}:{int(port)}），正在连接 Wi-Fi…"
            return False, self.last_sync_error or "写入失败：请先插上 USB 数据线完成一次配网"

    def clear_wifi(self) -> bool:
        with self._lock:
            seq = self._next_seq()
            return self._send_line(f"WIFI_CLEAR,{seq}", seq, allow_resync=False)

    def calibrate_touch(self) -> bool:
        with self._lock:
            seq = self._next_seq()
            return self._send_line(f"TOUCH_CAL,{seq}", seq, allow_resync=False)

    def touch_status(self) -> dict:
        with self._lock:
            seq = self._next_seq()
            if not self._send_line(f"TOUCH_STATUS,{seq}", seq, allow_resync=False):
                return {"ok": False, "error": self.last_sync_error}
            values = {"ok": True}
            for field in self.last_reply.split(",")[3:]:
                key, sep, value = field.partition("=")
                if sep and key in {"cal", "step", "x", "y", "z", "pressed", "z1", "z2", "xspan", "yspan"}:
                    try:
                        values[key] = int(value)
                    except ValueError:
                        pass
            return values

    def probe_reconnect(self, min_interval: float = 3.0) -> bool:
        """热插拔轻探针：断连时按节流间隔尝试重新打开串口并静默恢复全屋状态。"""
        with self._lock:
            if self._ser is not None and getattr(self._ser, "is_open", True):
                return True
            now = time.monotonic()
            if now - self._last_probe_at < min_interval:
                return False
            self._last_probe_at = now
            if not self._ensure_open():
                return False
            if self._needs_resync:
                self._needs_resync = False
                self._resync_state_locked()
            return True

    def status_dict(self, *, probe: bool = False) -> dict:
        if probe:
            self.probe_reconnect()
        with self._lock:
            connected = self._ser is not None and getattr(self._ser, "is_open", True)
            return {
                "connected": bool(connected),
                "port": self.port or "",
                "current_view": self.current_view,
                "mic_state": self.mic_state,
                "last_sync_ok": bool(self.last_sync_ok),
                "reconnect_count": self.reconnect_count,
                "error": self.last_sync_error,
            }

    def _resync_state_locked(self) -> bool:
        seq = self._next_seq()
        if not self._send_line(f"RESET,{seq}", seq, allow_resync=False):
            return False
        synced_any = False
        for room, devs in self.state.items():
            if (devs.get("light") or {}).get("on"):
                s = self._next_seq()
                b = int(devs["light"].get("brightness", 60))
                self._send_line(f"HOME,{s},{room},light,set_brightness,{b},__SYNC__", s, allow_resync=False)
                synced_any = True
            if (devs.get("ac") or {}).get("on"):
                s = self._next_seq()
                t = int(devs["ac"].get("temp", 26))
                self._send_line(f"HOME,{s},{room},ac,set_temp,{t},__SYNC__", s, allow_resync=False)
                synced_any = True
            if (devs.get("curtain") or {}).get("open"):
                s = self._next_seq()
                self._send_line(f"HOME,{s},{room},curtain,open,,__SYNC__", s, allow_resync=False)
                synced_any = True
            if (devs.get("tv") or {}).get("on"):
                s = self._next_seq()
                ch = int(devs["tv"].get("channel", 1))
                self._send_line(f"HOME,{s},{room},tv,set_channel,{ch},__SYNC__", s, allow_resync=False)
                vol = int(devs["tv"].get("volume", 20))
                if vol != 20:
                    s2 = self._next_seq()
                    self._send_line(f"HOME,{s2},{room},tv,set_volume,{vol},__SYNC__", s2, allow_resync=False)
                synced_any = True
            if (devs.get("fan") or {}).get("on"):
                s = self._next_seq()
                sp = int(devs["fan"].get("speed", 1))
                self._send_line(f"HOME,{s},{room},fan,set_speed,{sp},__SYNC__", s, allow_resync=False)
                synced_any = True
            if (devs.get("socket") or {}).get("on"):
                s = self._next_seq()
                self._send_line(f"HOME,{s},{room},socket,turn_on,,__SYNC__", s, allow_resync=False)
                synced_any = True
        return synced_any

    def resync_all(self) -> bool:
        """把当前全屋 5 房间 × 6 设备运行态无损全量重同步至 M5StickS3。"""
        with self._lock:
            self._needs_resync = False
            self._dirty_since_disconnect = False
            synced_any = self._resync_state_locked()
            if synced_any:
                s = self._next_seq()
                if self._send_line(f"ROOM,{s},overview", s, allow_resync=False):
                    self.current_view = "overview"
            return self.last_sync_ok

    def reset(self) -> None:
        with self._lock:
            super().reset()
            seq = self._next_seq()
            if not self._send_line(f"RESET,{seq}", seq):
                self._dirty_since_disconnect = True

    def close(self) -> None:
        self._reader_stop.set()
        ser = self._ser
        self._ser = None
        if ser is not None:
            try:
                ser.close()
            except Exception:
                pass
        t = self._reader_thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=0.5)
        self._reader_thread = None
