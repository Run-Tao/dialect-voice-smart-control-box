"""虚拟家居模拟器：无硬件即可完整演示与自动化测试。"""
from __future__ import annotations

import copy
import threading
import time

from ..understand import Command
from .base import ExecResult, Executor

DEFAULT_STATE = {
    "light": {"on": False, "brightness": 60},
    "ac": {"on": False, "temp": 26, "mode": "cool"},
    "tv": {"on": False, "channel": 1, "volume": 20},
    "curtain": {"open": False},
    "fan": {"on": False, "speed": 1},
    "socket": {"on": False},
    "gas_stove": {
        "on": False,
        "started_at": 0.0,
        "elapsed_s": 0,
        "alert_after_s": 15,
        "alert": False,
        "alert_reason": "",
    },
}

DEFAULT_ROOM_DEVICES: dict[str, list[str]] = {
    "living_room": ["light", "ac", "tv", "curtain", "fan", "socket"],
    "bedroom": ["light", "ac", "curtain", "fan", "socket"],
    "study": ["light", "ac", "curtain", "fan", "socket"],
    "kitchen": ["light", "gas_stove", "socket"],
    "bathroom": ["light", "socket"],
}

DEVICE_LABELS = {
    "light": "灯",
    "ac": "空调",
    "tv": "电视",
    "curtain": "窗帘",
    "fan": "风扇",
    "socket": "插座",
    "gas_stove": "煤气灶",
}


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class SimulatorExecutor(Executor):
    def __init__(
        self,
        rooms: list[str] | None = None,
        room_devices: dict[str, list[str]] | None = None,
    ):
        if room_devices is not None:
            self.room_devices = {r: list(devs) for r, devs in room_devices.items()}
            self.rooms = list(rooms) if rooms else list(self.room_devices.keys())
        else:
            self.rooms = list(rooms) if rooms else list(DEFAULT_ROOM_DEVICES.keys())
            self.room_devices = {
                r: list(DEFAULT_ROOM_DEVICES.get(r, DEFAULT_STATE.keys()))
                for r in self.rooms
            }
        self._lock = threading.RLock()
        self.state = self._make_initial_state()

    def _make_room_state(self, room: str) -> dict:
        devs = self.room_devices.get(room, list(DEFAULT_STATE.keys()))
        return {d: copy.deepcopy(DEFAULT_STATE[d]) for d in devs if d in DEFAULT_STATE}

    def _make_initial_state(self) -> dict:
        return {r: self._make_room_state(r) for r in self.rooms}

    def configure_room_devices(self, room_devices: dict[str, list[str]]) -> None:
        with self._lock:
            self.room_devices = {r: list(devs) for r, devs in room_devices.items()}
            self.rooms = list(self.room_devices.keys())
            self.state = self._make_initial_state()

    def _refresh_gas_alerts_locked(self) -> None:
        now = time.time()
        for devs in self.state.values():
            gs = devs.get("gas_stove")
            if not gs:
                continue
            if gs.get("on"):
                started = float(gs.get("started_at") or now)
                elapsed = max(0, int(now - started))
                gs["elapsed_s"] = elapsed
                threshold = int(gs.get("alert_after_s", 15))
                if elapsed >= threshold and not gs.get("alert"):
                    gs["alert"] = True
                    gs["alert_reason"] = f"厨房煤气灶已持续明火 {elapsed} 秒未关闭，请及时远程关闭安全阀"
                elif gs.get("alert") and gs.get("alert_reason", "").startswith("厨房煤气灶已持续明火"):
                    gs["alert_reason"] = f"厨房煤气灶已持续明火 {elapsed} 秒未关闭，请及时远程关闭安全阀"
            else:
                gs["started_at"] = 0.0
                gs["elapsed_s"] = 0
                gs["alert"] = False
                gs["alert_reason"] = ""

    def active_alerts(self) -> list[dict]:
        with self._lock:
            self._refresh_gas_alerts_locked()
            alerts: list[dict] = []
            for room_key, devs in self.state.items():
                gs = devs.get("gas_stove")
                if gs and gs.get("on") and gs.get("alert"):
                    alerts.append({
                        "type": "gas_stove",
                        "room": room_key,
                        "device": "gas_stove",
                        "title": "煤气灶远程关闭提醒",
                        "message": gs.get("alert_reason") or "检测到厨房煤气灶未关闭，请立即关闭安全阀",
                        "elapsed_s": int(gs.get("elapsed_s", 0)),
                    })
            return alerts

    def simulate_gas_forgot_alert(self, elapsed_s: int = 18) -> dict:
        with self._lock:
            kit = self.state.setdefault("kitchen", self._make_room_state("kitchen"))
            gs = kit.setdefault("gas_stove", copy.deepcopy(DEFAULT_STATE["gas_stove"]))
            gs["on"] = True
            gs["started_at"] = time.time() - max(15, int(elapsed_s))
            gs["elapsed_s"] = max(15, int(elapsed_s))
            gs["alert"] = True
            gs["alert_reason"] = f"厨房煤气灶已持续明火 {gs['elapsed_s']} 秒未关闭，请说「熄咗煤气炉」或点击一键远程关阀"
            return self.snapshot()

    def snapshot(self) -> dict:
        with self._lock:
            self._refresh_gas_alerts_locked()
            return copy.deepcopy(self.state)

    def reset(self) -> None:
        with self._lock:
            self.state = self._make_initial_state()

    def execute(self, cmd: Command, action_spec: dict) -> ExecResult:
        with self._lock:
            return self._execute_locked(cmd, action_spec)

    def _preserve_burning_gas_locked(self, reason: str) -> bool:
        """关闭普通电器或离家/睡前场景时，若煤气灶正处于明火态，不静默抹除，而是升级为强告警提醒。"""
        gs = (self.state.get("kitchen") or {}).get("gas_stove")
        if gs and gs.get("on"):
            gs["alert"] = True
            gs["alert_reason"] = reason
            return True
        return False

    def _execute_locked(self, cmd: Command, action_spec: dict) -> ExecResult:
        if cmd.device == "all" and cmd.action == "turn_off":
            scope = cmd.slots.get("scope", "house")
            burning_gs = copy.deepcopy((self.state.get("kitchen") or {}).get("gas_stove"))
            if scope == "room" and cmd.room in self.state:
                self.state[cmd.room] = self._make_room_state(cmd.room)
                msg = action_spec.get("feedback", "已关闭{room}所有设备").format(room=cmd.room_name)
                if cmd.room == "kitchen" and burning_gs and burning_gs.get("on"):
                    self.state["kitchen"]["gas_stove"] = burning_gs
                    self._preserve_burning_gas_locked("关闭厨房电器时检测到煤气灶仍未熄火！请说「熄咗煤气炉」或点击远程关阀")
                    msg = "已关闭厨房电器，⚠️提醒：煤气灶仍在明火运行，请说「关煤气灶」远程关闭安全阀"
            else:
                self.state = self._make_initial_state()
                msg = action_spec.get("feedback", "已关闭{room}所有设备").format(room="全屋")
                if burning_gs and burning_gs.get("on") and "kitchen" in self.state:
                    self.state["kitchen"]["gas_stove"] = burning_gs
                    self._preserve_burning_gas_locked("全屋关电时检测到厨房煤气灶仍未关闭！请说「熄咗煤气炉」或点击远程关阀")
                    msg = "已关闭全屋电器，⚠️安全提醒：厨房煤气灶仍未关闭，请说「关煤气灶」远程关阀"
            return ExecResult(True, msg, self.snapshot())

        if cmd.device == "scene":
            return self._execute_scene_locked(cmd.action, action_spec)

        room_key = cmd.room or self.rooms[0]
        room = self.state.setdefault(room_key, self._make_room_state(room_key))
        if cmd.device not in room:
            dev_label = DEVICE_LABELS.get(cmd.device, cmd.device)
            return ExecResult(False, f"{cmd.room_name}没有{dev_label}，无法执行", self.snapshot())
        dev = room[cmd.device]
        act, slots = cmd.action, cmd.slots

        if cmd.device == "gas_stove":
            if act == "turn_on":
                if slots.get("source") != "local_knob":
                    return ExecResult(False, "安全拦截：禁止语音远程开启明火煤气灶，请到厨房手动点火", self.snapshot())
                dev["on"] = True
                dev["started_at"] = time.time()
                dev["elapsed_s"] = 0
                dev["alert"] = False
                dev["alert_reason"] = ""
                return ExecResult(
                    True,
                    "厨房煤气灶已模拟手动点火（超过 15 秒未关或触发离家/睡眠模式将发出远程关闭提醒）",
                    self.snapshot(),
                )
            if act == "turn_off":
                dev["on"] = False
                dev["started_at"] = 0.0
                dev["elapsed_s"] = 0
                dev["alert"] = False
                dev["alert_reason"] = ""
                msg = action_spec.get("feedback", "已远程关闭{room}煤气灶安全阀，未关火提醒已解除").format(room=cmd.room_name)
                return ExecResult(True, msg, self.snapshot())
            return ExecResult(False, f"煤气灶不支持动作: {act}", self.snapshot())

        if act in ("turn_on", "open"):
            if cmd.device == "curtain":
                dev["open"] = True
            else:
                dev["on"] = True
        elif act == "turn_off":
            if cmd.device == "curtain":
                dev["open"] = False
            else:
                dev["on"] = False
        elif act == "close":
            dev["open"] = False
        elif act == "brighter":
            dev["on"] = True
            dev["brightness"] = _clamp(dev.get("brightness", 60) + 10, 10, 100)
        elif act == "dimmer":
            dev["brightness"] = _clamp(dev.get("brightness", 60) - 10, 10, 100)
        elif act == "temp_up":
            dev["on"] = True
            dev["temp"] = _clamp(dev.get("temp", 26) + slots.get("delta", 1), 16, 30)
        elif act == "temp_down":
            dev["on"] = True
            dev["temp"] = _clamp(dev.get("temp", 26) - slots.get("delta", 1), 16, 30)
        elif act == "set_temp":
            if "temperature" not in slots:
                return ExecResult(False, "请说明要设定的温度，例如「空调调到26度」")
            dev["on"] = True
            dev["temp"] = _clamp(slots["temperature"], 16, 30)
        elif act == "channel_up":
            dev["on"] = True
            dev["channel"] = dev.get("channel", 1) % 99 + 1
        elif act == "channel_down":
            dev["on"] = True
            dev["channel"] = (dev.get("channel", 1) - 2) % 99 + 1
        elif act == "volume_up":
            dev["volume"] = _clamp(dev.get("volume", 20) + 5, 0, 100)
        elif act == "volume_down":
            dev["volume"] = _clamp(dev.get("volume", 20) - 5, 0, 100)
        elif act == "speed_up":
            dev["on"] = True
            dev["speed"] = _clamp(dev.get("speed", 1) + 1, 1, 3)
        elif act == "speed_down":
            dev["speed"] = _clamp(dev.get("speed", 1) - 1, 1, 3)
        else:
            return ExecResult(False, f"模拟器不支持动作: {act}")

        msg = action_spec.get("feedback", "已执行").format(
            room=cmd.room_name, delta=slots.get("delta", 1), **dev)
        return ExecResult(True, msg, self.snapshot())

    def _execute_scene_locked(self, scene: str, action_spec: dict) -> ExecResult:
        if scene == "home":
            lr = self.state.setdefault("living_room", self._make_room_state("living_room"))
            if "light" in lr:
                lr["light"].update({"on": True, "brightness": 80})
            if "ac" in lr:
                lr["ac"].update({"on": True, "temp": 25})
            if "curtain" in lr:
                lr["curtain"]["open"] = True
        elif scene == "movie":
            lr = self.state.setdefault("living_room", self._make_room_state("living_room"))
            if "light" in lr:
                lr["light"].update({"on": True, "brightness": 30})
            if "curtain" in lr:
                lr["curtain"]["open"] = False
            if "tv" in lr:
                lr["tv"]["on"] = True
        elif scene == "sleep":
            burning_gs = copy.deepcopy((self.state.get("kitchen") or {}).get("gas_stove"))
            self.state = self._make_initial_state()
            br = self.state.setdefault("bedroom", self._make_room_state("bedroom"))
            if "light" in br:
                br["light"]["on"] = False
            if "curtain" in br:
                br["curtain"]["open"] = False
            if "ac" in br:
                br["ac"].update({"on": True, "temp": 26})
            if burning_gs and burning_gs.get("on") and "kitchen" in self.state:
                self.state["kitchen"]["gas_stove"] = burning_gs
                self._preserve_burning_gas_locked("睡前安全提醒：厨房煤气灶仍未关闭！请立即说「熄咗煤气炉」或点击远程关阀")
                return ExecResult(
                    True,
                    "已切换睡眠模式，⚠️安全提醒：厨房煤气灶仍未关闭，请说「熄咗煤气炉」远程关闭安全阀",
                    self.snapshot(),
                )
        elif scene == "away":
            burning_gs = copy.deepcopy((self.state.get("kitchen") or {}).get("gas_stove"))
            self.state = self._make_initial_state()
            if burning_gs and burning_gs.get("on") and "kitchen" in self.state:
                self.state["kitchen"]["gas_stove"] = burning_gs
                self._preserve_burning_gas_locked("离家安全提醒：厨房煤气灶尚未关闭！请立即说「熄咗煤气炉」或点击远程关阀")
                return ExecResult(
                    True,
                    "已关闭全屋电器，⚠️离家安全提醒：厨房煤气灶仍未关闭！请立即说「熄咗煤气炉」远程关阀",
                    self.snapshot(),
                )
        else:
            return ExecResult(False, f"模拟器不支持场景: {scene}")
        msg = action_spec.get("feedback", f"已切换场景: {scene}")
        return ExecResult(True, msg, self.snapshot())