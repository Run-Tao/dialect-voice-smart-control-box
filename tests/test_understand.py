from pathlib import Path

import pytest

from dialect_home.understand import CommandLibrary, Understander

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def u():
    lib = CommandLibrary(ROOT / "config" / "commands.yaml")
    return Understander(lib)


CASES = [
    # 粤语口语
    ("唔该帮我熄咗客厅盏灯", "light", "turn_off", "living_room", {}),
    ("帮我开客厅盏灯", "light", "turn_on", "living_room", {}),
    ("客厅盏灯较光啲", "light", "brighter", "living_room", {}),
    ("卧室灯较暗啲", "light", "dimmer", "bedroom", {}),
    ("开冷气", "ac", "turn_on", "living_room", {}),
    ("熄咗冷气", "ac", "turn_off", "living_room", {}),
    ("冷气较低两度", "ac", "temp_down", "living_room", {"delta": 2}),
    ("冷气调到二十六度", "ac", "set_temp", "living_room", {"temperature": 26}),
    ("卧室冷气较到廿八度", "ac", "set_temp", "bedroom", {"temperature": 28}),
    ("冷气冻啲", "ac", "temp_down", "living_room", {"delta": 1}),
    ("熄电视", "tv", "turn_off", "living_room", {}),
    ("电视大声啲", "tv", "volume_up", "living_room", {}),
    ("电视细声啲", "tv", "volume_down", "living_room", {}),
    ("帮我转台", "tv", "channel_up", "living_room", {}),
    ("拉开客厅窗帘", "curtain", "open", "living_room", {}),
    ("拉埋卧室窗帘", "curtain", "close", "bedroom", {}),
    ("风扇快啲", "fan", "speed_up", "living_room", {}),
    ("开厨房插座", "socket", "turn_on", "kitchen", {}),
    ("唔该熄咗睡房盏灯", "light", "turn_off", "bedroom", {}),
    # 普通话
    ("打开客厅的灯", "light", "turn_on", "living_room", {}),
    ("关掉卧室的灯", "light", "turn_off", "bedroom", {}),
    ("把空调打开", "ac", "turn_on", "living_room", {}),
    ("空调温度调低两度", "ac", "temp_down", "living_room", {"delta": 2}),
    ("空调调到二十四度", "ac", "set_temp", "living_room", {"temperature": 24}),
    ("关闭窗帘", "curtain", "close", "living_room", {}),
    ("打开书房的风扇", "fan", "turn_on", "study", {}),
    ("厨房的灯调暗一点", "light", "dimmer", "kitchen", {}),
    ("把客厅电视关掉", "tv", "turn_off", "living_room", {}),
    # 口音错字（ASR 同音误识）：窗连=窗帘，开等=开灯
    ("打开窗连", "curtain", "open", "living_room", {}),
    ("帮我开等", "light", "turn_on", "living_room", {}),
    # 实测 ASR 粤语近音变体：较到→降到、插座→插咗
    ("卧室冷气降到廿八度", "ac", "set_temp", "bedroom", {"temperature": 28}),
    ("熄咗浴室插咗", "socket", "turn_off", "bathroom", {}),
    # ASR 同音/近音扰动与语序变化（robust_dev 回归）
    ("客厅盏灯较光滴", "light", "brighter", "living_room", {}),
    ("开冷汽", "ac", "turn_on", "living_room", {}),
    ("熄咗冷汽", "ac", "turn_off", "living_room", {}),
    ("帮我开客厅展灯", "light", "turn_on", "living_room", {}),
    ("客厅电视大声滴", "tv", "volume_up", "living_room", {}),
    ("着灯", "light", "turn_on", "living_room", {}),
    ("返上一个台", "tv", "channel_down", "living_room", {}),
    ("较暗啲卧室盏灯", "light", "dimmer", "bedroom", {}),
    ("下一个台", "tv", "channel_up", "living_room", {}),
    ("冷气冻滴", "ac", "temp_down", "living_room", {"delta": 1}),
    ("空调冻一点", "ac", "temp_down", "living_room", {"delta": 1}),
    # 第 6 轮：守卫词边界不误伤 / 温度同义词 / ASR 字母变体 D
    ("帮妈咪开灯", "light", "turn_on", "living_room", {}),
    ("客厅特别暗开灯", "light", "turn_on", "living_room", {}),
    ("冷气暖滴", "ac", "temp_up", "living_room", {"delta": 1}),
    ("冷气凉滴", "ac", "temp_down", "living_room", {"delta": 1}),
    ("冷气冻D", "ac", "temp_down", "living_room", {"delta": 1}),
    ("客厅盏灯较暗D", "light", "dimmer", "living_room", {}),
]


@pytest.mark.parametrize("text,device,action,room,slots", CASES)
def test_parse(u, text, device, action, room, slots):
    cmd = u.parse(text)
    assert cmd is not None, f"未解析: {text}"
    assert cmd.device == device, f"{text}: device {cmd.device} != {device}"
    assert cmd.action == action, f"{text}: action {cmd.action} != {action}"
    assert cmd.room == room, f"{text}: room {cmd.room} != {room}"
    for k, v in slots.items():
        assert cmd.slots.get(k) == v, f"{text}: slot {k}={cmd.slots.get(k)} != {v}"


def test_gibberish_rejected(u):
    assert u.parse("今日天气真系好好") is None
    assert u.parse("") is None


def test_non_control_speech_acts_rejected(u):
    # 含设备词但非控制意图：观看/购买/损坏/疑问，不得产出可执行指令
    for text in ["我想看电视", "唔该帮我买部冷气", "盏灯系边度买嘅",
                 "空调坏咗点算", "电视真好看", "客厅灯好像坏了",
                 "灯太光", "灯唔够光", "空调唔冷", "风扇唔转",
                 "窗帘卡住拉唔开", "睇下电视", "查下客厅灯", "盏灯几钱",
                 "唔好开灯", "咪开冷气", "不要关窗帘", "别开电视",
                 "灯开咗未", "我开咗灯", "边个开咗灯", "唔想开灯", "唔使开冷气",
                 "如果落雨就关窗帘", "电视太大声", "灯好光", "风扇好快",
                 "冷气好冻", "米开冷气", "落雨就关窗帘", "灯开未"]:
        assert u.parse(text) is None, f"误执行: {text}"


def test_ambiguous_or_slotless_temp_rejected(u):
    assert u.parse("冷气调D") is None      # 升降歧义
    assert u.parse("空调设定") is None     # set_temp 缺温度槽


def test_desire_with_explicit_alias_still_executes(u):
    cmd = u.parse("我想开灯")
    assert cmd is not None and cmd.action == "turn_on"


def test_set_temp_without_number_rejected(u):
    assert u.parse("空调调到") is None


@pytest.mark.parametrize("text", [
    "灯没关", "不用开灯", "不用打开灯", "没有关窗帘", "唔使开灯", "别打开电视",
])
def test_negated_control_scope_rejected(u, text):
    assert u.parse(text) is None


def test_negation_scope_does_not_block_later_positive_command(u):
    cmd = u.parse("灯不够亮，开灯")
    assert cmd is not None and cmd.action == "turn_on"


@pytest.mark.parametrize("text", [
    "开灯又关灯",
    "打开灯再关灯",
    "空调调高又调低",
    "空调调到26度还是28度",
    "空调26度还是28度",
    "空调温度调高2度还是3度",
])
def test_competing_actions_or_slots_rejected(u, text):
    assert u.parse(text) is None


@pytest.mark.parametrize("text", [
    "打开客厅和卧室的灯",
    "开灯和风扇",
    "帮我把空调和电视关掉",
])
def test_competing_devices_or_rooms_rejected(u, text):
    assert u.parse(text) is None


@pytest.mark.parametrize("template", ["空调调到{}度", "空调温度设为{}度"])
@pytest.mark.parametrize("value", [0, 15, 31])
def test_temperature_out_of_range_rejected_in_exact_and_fuzzy_channels(u, template, value):
    assert u.parse(template.format(value)) is None


@pytest.mark.parametrize("template", ["空调调到{}度", "空调温度设为{}度"])
@pytest.mark.parametrize("value", [16, 30])
def test_temperature_range_boundaries_accepted(u, template, value):
    cmd = u.parse(template.format(value))
    assert cmd is not None
    assert cmd.action == "set_temp"
    assert cmd.slots == {"temperature": value}


def test_temperature_default_range_when_library_has_no_declaration(u, monkeypatch):
    monkeypatch.setitem(u.lib.devices["ac"]["actions"]["set_temp"], "range", None)
    assert u.parse("空调调到0度") is None
    assert u.parse("空调调到16度").slots == {"temperature": 16}


def test_multidialect_sichuan_and_gas_stove_routing(u):
    # 四川话/西南官话正样本
    c1 = u.parse("把客厅灯关嘎")
    assert c1 and (c1.room, c1.device, c1.action) == ("living_room", "light", "turn_off")

    c2 = u.parse("卧室空调打低两度")
    assert c2 and (c2.room, c2.device, c2.action) == ("bedroom", "ac", "temp_down") and c2.slots == {"delta": 2}

    c3 = u.parse("拉拢卧室窗帘")
    assert c3 and (c3.room, c3.device, c3.action) == ("bedroom", "curtain", "close")

    c4 = u.parse("书房风扇风整大")
    assert c4 and (c4.room, c4.device, c4.action) == ("study", "fan", "speed_up")

    c5 = u.parse("回屋头")
    assert c5 and (c5.device, c5.action) == ("scene", "home")

    c6 = u.parse("全屋关嘎")
    assert c6 and (c6.device, c6.action) == ("all", "turn_off")

    # 四川话否定守卫必须严格拦截
    assert u.parse("莫开客厅灯") is None
    assert u.parse("莫把空调关嘎") is None
    assert u.parse("莫回屋头") is None

    # 煤气灶未提房间名时自动路由至唯一拥有煤气灶的厨房
    g1 = u.parse("熄咗煤气炉")
    assert g1 and (g1.room, g1.device, g1.action) == ("kitchen", "gas_stove", "turn_off")

    g2 = u.parse("把煤气灶关嘎")
    assert g2 and (g2.room, g2.device, g2.action) == ("kitchen", "gas_stove", "turn_off")

    g3 = u.parse("打开煤气灶")
    assert g3 and (g3.room, g3.device, g3.action) == ("kitchen", "gas_stove", "turn_on")

    # 显式说出非厨房房间则保留房间供执行器按常识拒执
    g4 = u.parse("关闭卧室煤气灶")
    assert g4 and (g4.room, g4.device, g4.action) == ("bedroom", "gas_stove", "turn_off")