from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter, resample_poly

TARGET_SR = 16000


@dataclass
class AudioClip:
    samples: np.ndarray  # float32, mono, [-1, 1]
    sr: int = TARGET_SR

    @property
    def duration(self) -> float:
        return len(self.samples) / self.sr


def to_mono_16k(samples: np.ndarray, sr: int) -> AudioClip:
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    if sr != TARGET_SR:
        from math import gcd

        g = gcd(int(sr), TARGET_SR)
        samples = resample_poly(samples, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return AudioClip(samples=samples, sr=TARGET_SR)


def condition_mic_audio(clip: AudioClip, *, target_peak: float = 0.70,
                        min_speech_peak: float = 0.015, max_gain: float = 8.0) -> AudioClip:
    """麦克风音频前端调理：去直流 + 80 Hz 一阶高通去喷麦低频 + 安全峰值 AGC。"""
    x = np.asarray(clip.samples, dtype=np.float32)
    if x.size == 0:
        return clip
    x = x - float(np.mean(x))
    # 一阶高通 y[n] = a*(y[n-1] + x[n] - x[n-1])，16kHz 下 a=0.986 对应约 35 Hz 截止（保留男声基频）
    alpha = 0.986
    x = lfilter([alpha, -alpha], [1.0, -alpha], x).astype(np.float32)
    peak = float(np.max(np.abs(x)))
    if min_speech_peak < peak < target_peak:
        gain = min(target_peak / peak, max_gain)
        x = x * gain
    elif peak > 0.98:
        x = x * (0.95 / peak)
    return AudioClip(samples=np.clip(x, -0.98, 0.98).astype(np.float32), sr=clip.sr)


def load_wav(path: str | Path) -> AudioClip:
    samples, sr = sf.read(str(path), dtype="float32", always_2d=False)
    return to_mono_16k(samples, sr)


def save_wav(path: str | Path, clip: AudioClip) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), clip.samples, clip.sr, subtype="PCM_16")


def record(seconds: float, sr: int = TARGET_SR) -> AudioClip:
    import sounddevice as sd

    frames = int(seconds * sr)
    data = sd.rec(frames, samplerate=sr, channels=1, dtype="float32")
    sd.wait()
    return to_mono_16k(data[:, 0], sr)