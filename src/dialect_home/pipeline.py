"""流水线编排：音频 → ASR → 归一化 → 理解 → 执行 → 反馈 + 指标。"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .asr import AsrBackend, build_asr
from .audio import AudioClip, load_wav
from .executor import Executor, build_executor
from .normalize import normalize
from .tts import Tts
from .understand import Command, CommandLibrary, Understander

ROOT = Path(__file__).resolve().parents[2]


def load_settings(path: str | Path | None = None) -> dict:
    import yaml

    path = Path(path) if path else ROOT / "config" / "settings.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@dataclass
class PipelineResult:
    raw_text: str = ""
    language: str = ""
    backend: str = ""
    normalized_text: str = ""
    command: dict | None = None
    ok: bool = False
    feedback: str = ""
    status: str = "rejected"
    needs_confirmation: bool = False
    timings_ms: dict = field(default_factory=dict)
    error: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


class Pipeline:
    def __init__(self, settings: dict | None = None, asr: AsrBackend | None = None,
                 executor: Executor | None = None, tts: Tts | None = None):
        self.settings = settings or load_settings()
        self._asr = asr
        self._asr_lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self.executor = executor or build_executor(self.settings["executor"])
        ucfg = self.settings["understand"]
        self.lib = CommandLibrary(ROOT / "config" / "commands.yaml")
        if executor is None and hasattr(self.executor, "configure_room_devices"):
            self.executor.configure_room_devices(self.lib.room_devices)
        self.understander = Understander(
            self.lib,
            fuzzy_threshold=ucfg.get("fuzzy_threshold", 78),
            entity_threshold=ucfg.get("entity_threshold", 85),
            default_room=ucfg.get("default_room", "living_room"),
        )
        self.min_execute_confidence = float(ucfg.get("min_execute_confidence", 0.85))
        self.command_profile = ucfg.get("command_profile", "core")
        self.core_actions = ucfg.get("core_actions", {})
        tcfg = self.settings.get("tts", {})
        self.tts = tts or Tts(enabled=tcfg.get("enabled", True),
                              engine=tcfg.get("engine", "pyttsx3"),
                              edge_voice=tcfg.get("edge_voice", "zh-CN-XiaoxiaoNeural"))
        self.log_path = ROOT / self.settings.get("logging", {}).get(
            "interactions_file", "data/results/interactions.jsonl")

    @property
    def asr(self) -> AsrBackend:
        if self._asr is None:
            with self._asr_lock:
                if self._asr is None:
                    models_dir = ROOT / self.settings["asr"].get("models_dir", "models")
                    self._asr = build_asr(self.settings["asr"], models_dir=str(models_dir))
        return self._asr

    @property
    def asr_ready(self) -> bool:
        return self._asr is not None

    def warm_asr(self) -> AsrBackend:
        return self.asr

    def process_audio(self, clip: AudioClip, language: str | None = None,
                      _load_ms: float | None = None,
                      _wav_path: str | Path | None = None) -> PipelineResult:
        started_at = time.perf_counter()
        result = PipelineResult()
        if _load_ms is not None:
            result.timings_ms["load"] = round(_load_ms, 1)
        t0 = time.perf_counter()
        asr = self.asr
        init_ms = (time.perf_counter() - t0) * 1000
        if init_ms >= 1:
            result.timings_ms["model_init"] = round(init_ms, 1)
        lang = language or self.settings["asr"].get("language", "auto")
        with self._infer_lock:
            if _wav_path is not None and asr.name == "mock":
                asr.last_path = Path(_wav_path)
            asr_res = asr.transcribe(clip, language=lang)
        result.raw_text = asr_res.text
        result.language = asr_res.language
        result.backend = asr_res.backend
        result.timings_ms["asr"] = round(asr_res.ms, 1)
        self._finish(result, started_at, _load_ms or 0)
        return result

    def process_wav(self, path: str | Path, language: str | None = None) -> PipelineResult:
        path = Path(path)
        t0 = time.perf_counter()
        clip = load_wav(path)
        load_ms = (time.perf_counter() - t0) * 1000
        return self.process_audio(clip, language=language, _load_ms=load_ms,
                                  _wav_path=path)

    def process_text(self, text: str) -> PipelineResult:
        started_at = time.perf_counter()
        result = PipelineResult(raw_text=text, backend="text-input")
        self._finish(result, started_at)
        return result

    def _finish(self, result: PipelineResult, started_at: float,
                base_ms: float = 0) -> None:
        t0 = time.perf_counter()
        result.normalized_text = normalize(result.raw_text)
        cmd: Command | None = self.understander.parse_normalized(result.normalized_text)
        result.timings_ms["nlu"] = round((time.perf_counter() - t0) * 1000, 1)
        if cmd is None:
            result.status = "rejected"
            result.error = "未识别到可执行的家居指令"
            result.feedback = "不好意思，我没听清要控制哪个设备，请再说一次"
        else:
            result.command = cmd.to_dict()
            if not self._action_allowed(cmd):
                result.status = "unsupported"
                result.error = "当前核心演示模式不支持该命令"
                result.feedback = "当前仅支持灯、空调和风扇的开关，请说这六条指令之一"
            elif cmd.confidence < self.min_execute_confidence:
                result.status = "needs_confirmation"
                result.needs_confirmation = True
                result.error = "识别置信度不足，未执行"
                result.feedback = (f"我可能听成要控制{cmd.room_name}{self.lib.devices[cmd.device]['name']}，"
                                   "但把握不足，未执行；请明确说出设备名称后再说一次")
            else:
                action_spec = self.lib.devices[cmd.device]["actions"][cmd.action]
                t0 = time.perf_counter()
                exec_res = self.executor.execute(cmd, action_spec)
                result.timings_ms["exec"] = round((time.perf_counter() - t0) * 1000, 1)
                result.status = "executed" if exec_res.ok else "failed"
                result.ok = exec_res.ok
                result.feedback = exec_res.message
        if result.status != "executed" and hasattr(self.executor, "notify_info"):
            tag = "err" if result.status == "failed" else "warn"
            if result.status == "failed" and result.feedback:
                self.executor.notify_info(tag, result.feedback.strip())
            else:
                short_raw = (result.raw_text or result.feedback or "未识别").strip()
                prefix = {"rejected": "未识别: ", "needs_confirmation": "待确认: ",
                          "unsupported": "未开放: ", "failed": "失败: "}.get(result.status, "")
                self.executor.notify_info(tag, prefix + short_raw)
        result.timings_ms["total"] = round(
            (time.perf_counter() - started_at) * 1000 + base_ms, 1)
        self.tts.speak(result.feedback)
        self._log(result)

    def _action_allowed(self, cmd: Command) -> bool:
        if self.command_profile != "core":
            return True
        return cmd.action in self.core_actions.get(cmd.device, [])

    def _log(self, result: PipelineResult) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **result.to_dict()}
        with self.log_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")