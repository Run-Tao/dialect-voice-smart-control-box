"""M5StickS3 串口同步执行器单元测试（离线 fake serial）。"""
from __future__ import annotations

from dialect_home.executor.m5_serial import M5StickS3SerialExecutor
from dialect_home.understand import Command


class _FakeSerial:
    def __init__(self, port, baudrate, timeout=1.0):
        self.port = port
        self.baudrate = baudrate
        self.timeout = timeout
        self.is_open = True
        self.written: list[str] = []
        self.responses: list[bytes] = []

    def reset_input_buffer(self):
        pass

    def write(self, data: bytes):
        line = data.decode("utf-8").strip()
        self.written.append(line)
        parts = line.split(",")
        seq = parts[1] if len(parts) >= 2 else "0"
        if not self.responses:
            self.responses.append(f"ACK,{seq},OK\n".encode("utf-8"))
        return len(data)

    def readline(self) -> bytes:
        return self.responses.pop(0) if self.responses else b""

    def close(self):
        self.is_open = False


def test_touch_rx_dispatches_without_eating_ack_and_rejects_duplicate_or_invalid_actions():
    import threading

    ex = M5StickS3SerialExecutor(port="COM_FAKE", boot_wait=0.0, serial_factory=_FakeSerial)
    completed = threading.Event()
    received = []

    def touch(payload):
        received.append(payload)
        completed.set()

    ex.set_touch_callback(touch)
    ex._handle_incoming_line("TOUCH_ACTION,42,living_room,light,turn_on")
    assert completed.wait(2)
    ex._handle_incoming_line("TOUCH_ACTION,42,living_room,light,turn_on")
    ex._handle_incoming_line("TOUCH_ACTION,43,bathroom,tv,turn_on")
    ex._handle_incoming_line("TOUCH_ACTION,44,kitchen,gas_stove,turn_on")
    ex._handle_incoming_line("TOUCH_ACTION,x,living_room,light,turn_on")
    ex._handle_incoming_line("TOUCH_RAW,1,2,3")
    ex._handle_incoming_line("ACK,99,OK")
    assert received == [{"room": "living_room", "device": "light", "action": "turn_on"}]
    assert ex._reply_queue.get_nowait() == "ACK,99,OK"
    assert ex._reply_queue.empty()


def test_touch_diagnostics_returns_board_calibration_and_pressure_fields():
    ex = M5StickS3SerialExecutor(port="COM_FAKE", boot_wait=0.0, serial_factory=_FakeSerial)
    seq = (ex._seq + 1) & 0xFFFFFFFF
    ex._ser.responses.append(f"ACK,{seq},OK,cal=1,step=0,x=1500,y=2200,z=900,pressed=1,z1=300,z2=3495,xspan=12,yspan=20\n".encode())
    assert ex.touch_status() == {"ok": True, "cal": 1, "step": 0, "x": 1500,
                                 "y": 2200, "z": 900, "pressed": 1, "z1": 300,
                                 "z2": 3495, "xspan": 12, "yspan": 20}


def test_m5_serial_executes_and_syncs_home_command():
    holder = {}

    def factory(port, baudrate, timeout=1.0):
        holder["ser"] = _FakeSerial(port, baudrate, timeout)
        return holder["ser"]

    ex = M5StickS3SerialExecutor(port="COM_FAKE", boot_wait=0.0, serial_factory=factory)
    cmd = Command(
        device="ac",
        action="set_temp",
        room="bedroom",
        room_name="卧室",
        slots={"temperature": 23},
        confidence=0.98,
    )
    res = ex.execute(cmd, {"feedback": "{room}空调已设定为{temp}度"})
    assert res.ok is True
    assert ex.state["bedroom"]["ac"]["on"] is True
    assert ex.state["bedroom"]["ac"]["temp"] == 23
    assert ex.last_sync_ok is True
    assert holder["ser"].written[-1].startswith("HOME,")
    assert ",bedroom,ac,set_temp,23,卧室空调已设定为23度" in holder["ser"].written[-1]


def test_m5_serial_skips_boot_banner_and_handles_info_and_reset():
    holder = {}

    def factory(port, baudrate, timeout=1.0):
        ser = _FakeSerial(port, baudrate, timeout)
        holder["ser"] = ser
        return ser

    ex = M5StickS3SerialExecutor(port="COM_FAKE", boot_wait=0.0, serial_factory=factory)
    next_seq = (ex._seq + 1) & 0xFFFFFFFF
    holder["ser"].responses.extend([
        b"BOOT,M5STICKS3_DIALECTVOICE,READY,version=0.2.0\n",
        b"STATE,0,LIGHT=off,CURTAIN=closed\n",
        f"ACK,{next_seq},OK\n".encode("utf-8"),
    ])
    assert ex.notify_info("warn", "未识别, 测试") is True
    assert "未识别， 测试" in holder["ser"].written[-1]

    ex.reset()
    assert holder["ser"].written[-1].startswith("RESET,")
    assert ex.last_sync_ok is True


def test_m5_serial_status_and_resync_all():
    holder = {}

    def factory(port, baudrate, timeout=1.0):
        ser = _FakeSerial(port, baudrate, timeout)
        holder["ser"] = ser
        return ser

    ex = M5StickS3SerialExecutor(port="COM_FAKE", boot_wait=0.0, serial_factory=factory)
    st = ex.status_dict()
    assert st["connected"] is True
    assert st["port"] == "COM_FAKE"

    ex.state["living_room"]["light"]["on"] = True
    ex.state["living_room"]["light"]["brightness"] = 90
    ex.state["bedroom"]["ac"]["on"] = True
    ex.state["bedroom"]["ac"]["temp"] = 22
    ex.state["living_room"]["tv"]["on"] = True
    ex.state["living_room"]["tv"]["channel"] = 7
    ex.state["living_room"]["tv"]["volume"] = 45
    ex.state["study"]["fan"]["on"] = True
    ex.state["study"]["fan"]["speed"] = 3
    holder["ser"].written.clear()

    assert ex.resync_all() is True
    assert holder["ser"].written[0].startswith("RESET,")
    assert any(",living_room,light,set_brightness,90,__SYNC__" in w for w in holder["ser"].written)
    assert any(",bedroom,ac,set_temp,22,__SYNC__" in w for w in holder["ser"].written)
    assert any(",living_room,tv,set_channel,7,__SYNC__" in w for w in holder["ser"].written)
    assert any(",living_room,tv,set_volume,45,__SYNC__" in w for w in holder["ser"].written)
    assert any(",study,fan,set_speed,3,__SYNC__" in w for w in holder["ser"].written)
    assert holder["ser"].written[-1].endswith(",overview")
    assert ex.status_dict()["current_view"] == "overview"


def test_resolve_local_model_prefers_existing_snapshot(tmp_path):
    from dialect_home.asr.sensevoice import _resolve_local_model

    snap = tmp_path / "models" / "iic--SenseVoiceSmall" / "snapshots" / "master"
    snap.mkdir(parents=True)
    (snap / "model.pt").write_bytes(b"stub")
    assert _resolve_local_model(tmp_path, "iic/SenseVoiceSmall") == str(snap)
    assert _resolve_local_model(tmp_path, "iic/missing_model") == "iic/missing_model"


def test_house_and_room_all_off_nlu_and_m5_sync():
    from pathlib import Path
    from dialect_home.understand import CommandLibrary, Understander

    lib = CommandLibrary(Path(__file__).resolve().parents[1] / "config" / "commands.yaml")
    u = Understander(lib)

    c_house = u.parse("熄晒所有电器")
    assert c_house is not None and c_house.device == "all" and c_house.action == "turn_off"
    assert c_house.slots["scope"] == "house"

    c_room = u.parse("把客厅全部关掉")
    assert c_room is not None and c_room.device == "all" and c_room.room == "living_room"
    assert c_room.slots["scope"] == "room"

    holder = {}

    def factory(port, baudrate, timeout=1.0):
        ser = _FakeSerial(port, baudrate, timeout)
        holder["ser"] = ser
        return ser

    ex = M5StickS3SerialExecutor(port="COM_FAKE", boot_wait=0.0, serial_factory=factory)
    ex.state["living_room"]["light"]["on"] = True
    ex.state["bedroom"]["ac"]["on"] = True

    res_room = ex.execute(c_room, lib.devices["all"]["actions"]["turn_off"])
    assert res_room.ok is True
    assert ex.state["living_room"]["light"]["on"] is False
    assert ex.state["bedroom"]["ac"]["on"] is True
    assert holder["ser"].written[-1].startswith("ROOM_OFF,")

    res_house = ex.execute(c_house, lib.devices["all"]["actions"]["turn_off"])
    assert res_house.ok is True
    assert ex.state["bedroom"]["ac"]["on"] is False
    assert holder["ser"].written[-1].startswith("RESET,")


def test_m5_serial_reconnect_triggers_auto_resync():
    instances = []

    def factory(port, baudrate, timeout=1.0):
        ser = _FakeSerial(port, baudrate, timeout)
        instances.append(ser)
        return ser

    ex = M5StickS3SerialExecutor(port="COM_FAKE", boot_wait=0.0, serial_factory=factory)
    ex.state["kitchen"]["socket"]["on"] = True
    ex.close()  # 模拟拔线断连

    cmd = Command(
        device="light", action="turn_on", room="living_room",
        room_name="客厅", slots={}, confidence=1.0,
    )
    res = ex.execute(cmd, {"feedback": "已为你打开客厅的灯"})
    assert res.ok is True
    assert ex.reconnect_count == 1
    assert len(instances) == 2
    sent = instances[-1].written
    assert sent[0].startswith("RESET,")
    assert any(",kitchen,socket,turn_on,,__SYNC__" in w for w in sent)
    assert sent[-1].startswith("HOME,") and ",living_room,light,turn_on," in sent[-1]


def test_m5_serial_hotplug_from_cold_start_syncs_offline_state():
    plugged = {"ready": False}
    instances = []

    def factory(port, baudrate, timeout=1.0):
        if not plugged["ready"]:
            raise OSError("port not present")
        ser = _FakeSerial(port, baudrate, timeout)
        instances.append(ser)
        return ser

    ex = M5StickS3SerialExecutor(port="COM_FAKE", boot_wait=0.0, serial_factory=factory)
    assert ex.status_dict()["connected"] is False

    # 离线期间在 Web 执行了指令
    cmd = Command(
        device="ac", action="set_temp", room="study",
        room_name="书房", slots={"temperature": 21}, confidence=1.0,
    )
    res = ex.execute(cmd, {"feedback": "{room}空调已设定为{temp}度"})
    assert res.ok is True
    assert ex.state["study"]["ac"]["temp"] == 21

    # 稍后插上 M5StickS3，由 probe_reconnect 自动恢复全屋状态
    plugged["ready"] = True
    assert ex.probe_reconnect(min_interval=0.0) is True
    assert ex.status_dict()["connected"] is True
    assert len(instances) == 1
    assert any(",study,ac,set_temp,21,__SYNC__" in w for w in instances[0].written)


def test_scene_modes_nlu_and_m5_sync():
    from pathlib import Path
    from dialect_home.understand import CommandLibrary, Understander

    lib = CommandLibrary(Path(__file__).resolve().parents[1] / "config" / "commands.yaml")
    u = Understander(lib)

    c_home = u.parse("返到屋企")
    assert c_home is not None and c_home.device == "scene" and c_home.action == "home"
    c_movie = u.parse("观影模式")
    assert c_movie is not None and c_movie.device == "scene" and c_movie.action == "movie"
    c_sleep = u.parse("准备瞓觉")
    assert c_sleep is not None and c_sleep.device == "scene" and c_sleep.action == "sleep"
    c_away = u.parse("出门模式")
    assert c_away is not None and c_away.device == "scene" and c_away.action == "away"
    assert u.parse("不要睡眠模式") is None
    assert u.parse("我想看电视") is None

    holder = {}

    def factory(port, baudrate, timeout=1.0):
        ser = _FakeSerial(port, baudrate, timeout)
        holder["ser"] = ser
        return ser

    ex = M5StickS3SerialExecutor(port="COM_FAKE", boot_wait=0.0, serial_factory=factory)
    r_home = ex.execute(c_home, lib.devices["scene"]["actions"]["home"])
    assert r_home.ok is True
    assert ex.state["living_room"]["light"]["on"] is True
    assert ex.state["living_room"]["light"]["brightness"] == 80
    assert ex.state["living_room"]["ac"]["temp"] == 25
    assert ex.state["living_room"]["curtain"]["open"] is True
    assert any(",scene," in w for w in holder["ser"].written)

    r_sleep = ex.execute(c_sleep, lib.devices["scene"]["actions"]["sleep"])
    assert r_sleep.ok is True
    assert ex.state["living_room"]["light"]["on"] is False
    assert ex.state["bedroom"]["ac"]["on"] is True and ex.state["bedroom"]["ac"]["temp"] == 26
    assert ex.status_dict()["current_view"] == "bedroom"


def test_m5_mic_chunk_assembly_and_callback():
    import base64
    import threading
    import numpy as np

    def factory(port, baudrate, timeout=1.0):
        return _FakeSerial(port, baudrate, timeout)

    ex = M5StickS3SerialExecutor(port="COM_FAKE", boot_wait=0.0, serial_factory=factory)
    got = {}
    done = threading.Event()

    def on_audio(pcm, sr):
        got["pcm"] = pcm
        got["sr"] = sr
        done.set()

    ex.set_mic_callback(on_audio)
    ex._handle_incoming_line("MIC_STATE,recording")
    assert ex.status_dict()["mic_state"] == "recording"

    raw_i16 = np.array([0, 8192, -8192, 16384], dtype="<i2").tobytes()
    b64 = base64.b64encode(raw_i16).decode("ascii")
    ex._handle_incoming_line("MIC_START,7,16000,4")
    ex._handle_incoming_line(f"MIC_CHUNK,7,{b64}")
    ex._handle_incoming_line("MIC_END,7")
    assert done.wait(timeout=2.0)
    assert got["sr"] == 16000
    assert len(got["pcm"]) == 4
    assert float(np.max(np.abs(got["pcm"]))) > 0.2


def test_m5_serial_configure_wifi_base64():
    import base64

    holder = {}

    def factory(port, baudrate, timeout=1.0):
        ser = _FakeSerial(port, baudrate, timeout)
        holder["ser"] = ser
        return ser

    ex = M5StickS3SerialExecutor(port="COM_FAKE", boot_wait=0.0, serial_factory=factory)
    ok, msg = ex.configure_wifi("演示 热点,2.4G", "p@ss,123", "192.168.137.1", 8000)
    assert ok is True and "192.168.137.1:8000" in msg
    line = holder["ser"].written[-1]
    parts = line.split(",")
    assert parts[0] == "WIFI_SET_B64" and parts[4] == "192.168.137.1" and parts[5] == "8000"
    assert base64.b64decode(parts[2]).decode("utf-8") == "演示 热点,2.4G"
    assert base64.b64decode(parts[3]).decode("utf-8") == "p@ss,123"
