"""虚拟家居模拟器：无硬件即可完整演示与自动化测试。"""
from __future__ import annotations

import copy
import threading

from ..understand import Command
from .base import ExecResult, Executor

DEFAULT_STATE = {
    "light": {"on": False, "brightness": 60},
    "ac": {"on": False, "temp": 26, "mode": "cool"},
    "tv": {"on": False, "channel": 1, "volume": 20},
    "curtain": {"open": False},
    "fan": {"on": False, "speed": 1},
    "socket": {"on": False},
}

DEFAULT_ROOM_DEVICES: dict[str, list[str]] = {
    "living_room": ["light", "ac", "tv", "curtain", "fan", "socket"],
    "bedroom": ["light", "ac", "curtain", "fan", "socket"],
    "study": ["light", "ac", "curtain", "fan", "socket"],
    "kitchen": ["light", "socket"],
    "bathroom": ["light", "socket"],
}

DEVICE_LABELS = {
    "light": "灯",
    "ac": "空调",
    "tv": "电视",
    "curtain": "窗帘",
    "fan": "风扇",
    "socket": "插座",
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

    def snapshot(self) -> dict:
        with self._lock:
            return copy.deepcopy(self.state)

    def reset(self) -> None:
        with self._lock:
            self.state = self._make_initial_state()

    def execute(self, cmd: Command, action_spec: dict) -> ExecResult:
        with self._lock:
            return self._execute_locked(cmd, action_spec)

    def _execute_locked(self, cmd: Command, action_spec: dict) -> ExecResult:
        if cmd.device == "all" and cmd.action == "turn_off":
            scope = cmd.slots.get("scope", "house")
            if scope == "room" and cmd.room in self.state:
                self.state[cmd.room] = self._make_room_state(cmd.room)
                msg = action_spec.get("feedback", "已关闭{room}所有设备").format(room=cmd.room_name)
            else:
                self.state = self._make_initial_state()
                msg = action_spec.get("feedback", "已关闭{room}所有设备").format(room="全屋")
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
            self.state = self._make_initial_state()
            br = self.state.setdefault("bedroom", self._make_room_state("bedroom"))
            if "light" in br:
                br["light"]["on"] = False
            if "curtain" in br:
                br["curtain"]["open"] = False
            if "ac" in br:
                br["ac"].update({"on": True, "temp": 26})
        elif scene == "away":
            self.state = self._make_initial_state()
        else:
            return ExecResult(False, f"模拟器不支持场景: {scene}")
        msg = action_spec.get("feedback", f"已切换场景: {scene}")
        return ExecResult(True, msg, self.snapshot())