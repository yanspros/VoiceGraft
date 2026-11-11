# -*- coding: utf-8 -*-
"""
Stage 4: Broadcast Mastering Chain & Safe Breath Envelope Guard
===============================================================
Why standard FFmpeg `silenceremove` ruins TTS narration:
- Hard threshold gating (`silenceremove=-42dB`) clips unvoiced initial consonants
  (e.g., `b`, `p`, `s`, `sh` in Chinese words like "不看") and chops trailing modal
  particles (e.g., "了", "呢"), creating unnatural clicks and abrupt cutoffs.

How `BroadcastMasteringChain` fixes this:
1. Broadcast EQ & Dynamics:
   - `highpass=f=85`: Cleans sub-bass plosive rumble.
   - `equalizer=f=220:t=q:w=1.5:g=-1.8`: Removes boxy low-mid muddiness.
   - `equalizer=f=3400:t=q:w=1.3:g=2.2`: Smooth presence boost without harsh sibilance.
   - `treble=g=1.0:f=6800`: Adds studio condenser air.
   - `acompressor=threshold=-20dB:ratio=2.2:attack=10:release=120:makeup=1.8`: Gentle broadcast leveling.
2. Safe 10ms RMS Envelope Boundary Guard:
   - Detects active speech boundaries at `-51 dBFS` (`rms > 0.0028`).
   - Preserves a mandatory **55ms consonant head guard** and **95ms vowel tail decay guard**,
     finished with a `22ms` linear fade-in and `40ms` cosine fade-out.
"""
import shutil
import subprocess
import wave
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


class BroadcastMasteringChain:
    """Broadcast-grade vocal enhancement and non-destructive silence boundary trimmer."""

    def __init__(
        self,
        atempo: float = 1.03,
        sample_rate: int = 48000,
        head_guard_s: float = 0.055,
        tail_guard_s: float = 0.095,
    ):
        self.atempo = atempo
        self.sample_rate = sample_rate
        self.head_guard_s = head_guard_s
        self.tail_guard_s = tail_guard_s
        self.ffmpeg = shutil.which("ffmpeg") or "ffmpeg"

    def process_file(self, raw_wav: Path | str, out_wav: Path | str) -> Path:
        raw_wav = Path(raw_wav)
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp_wav = out_wav.with_suffix(".tmp.wav")

        af_parts = []
        if abs(self.atempo - 1.0) > 0.005:
            af_parts.append(f"atempo={self.atempo:.3f}")
        af_parts.extend([
            "highpass=f=85",
            "equalizer=f=220:t=q:w=1.5:g=-1.8",
            "equalizer=f=3400:t=q:w=1.3:g=2.2",
            "treble=g=1.0:f=6800",
            "acompressor=threshold=-20dB:ratio=2.2:attack=10:release=120:makeup=1.8",
        ])
        af = ",".join(af_parts)

        subprocess.run(
            [
                self.ffmpeg, "-y", "-v", "error",
                "-i", str(raw_wav),
                "-af", af,
                "-ar", str(self.sample_rate),
                "-ac", "1",
                str(tmp_wav),
            ],
            check=True,
        )

        with wave.open(str(tmp_wav), "rb") as w:
            sig = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
        tmp_wav.unlink(missing_ok=True)

        sr = self.sample_rate
        win = int(0.010 * sr)
        n_win = max(1, len(sig) // win)
        rms = np.array([float(np.sqrt(np.mean(sig[i * win : (i + 1) * win] ** 2))) for i in range(n_win)])
        active_idx = np.where(rms > 0.0028)[0]

        if len(active_idx) > 0:
            i_start = max(0, int(active_idx[0] * win - self.head_guard_s * sr))
            i_end = min(len(sig), int((active_idx[-1] + 1) * win + self.tail_guard_s * sr))
            sig = sig[i_start:i_end]

        fade_in = min(len(sig) // 6, int(0.022 * sr))
        fade_out = min(len(sig) // 5, int(0.040 * sr))
        if fade_in > 1:
            sig[:fade_in] *= np.linspace(0.0, 1.0, fade_in, dtype=np.float32)
        if fade_out > 1:
            sig[-fade_out:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, fade_out, dtype=np.float32)))

        sf.write(str(out_wav), np.clip(sig, -0.999, 0.999), sr, subtype="PCM_16")
        return out_wav


def mix_vocal_with_bgm(
    vocal_wav: Path | str,
    bgm_stereo_wav: Path | str,
    out_master_wav: Path | str,
    target_duration_s: Optional[float] = None,
    bgm_gain: float = 0.92,
    ducking_strength: float = 0.28,
) -> Path:
    """
    Mix a synthesized dry vocal with a Demucs-isolated stereo BGM stem,
    applying smooth sidechain-style envelope ducking when speech is active.
    """
    vocal_np, v_sr = sf.read(str(vocal_wav), dtype="float32")
    if vocal_np.ndim > 1:
        vocal_np = np.mean(vocal_np, axis=1)

    bgm_np, b_sr = sf.read(str(bgm_stereo_wav), dtype="float32")
    if bgm_np.ndim == 1:
        bgm_np = np.stack([bgm_np, bgm_np], axis=-1)

    if v_sr != b_sr:
        vocal_np = resample_poly(vocal_np, b_sr, v_sr).astype(np.float32)

    target_n = int(target_duration_s * b_sr) if target_duration_s else len(bgm_np)
    if len(vocal_np) < target_n:
        vocal_np = np.pad(vocal_np, (0, target_n - len(vocal_np)))
    else:
        vocal_np = vocal_np[:target_n]

    if len(bgm_np) < target_n:
        reps = (target_n // len(bgm_np)) + 1
        bgm_np = np.tile(bgm_np, (reps, 1))[:target_n]
    else:
        bgm_np = bgm_np[:target_n]

    # Normalize vocal peak to 0.86
    v_peak = float(np.max(np.abs(vocal_np)))
    if v_peak > 1e-4:
        vocal_np = vocal_np * (0.86 / v_peak)

    # Smooth 80ms RMS envelope for dynamic BGM ducking
    win = max(1, int(0.080 * b_sr))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    env = np.sqrt(np.convolve(vocal_np ** 2, kernel, mode="same"))
    env_norm = np.clip(env / 0.18, 0.0, 1.0)
    duck_curve = (1.0 - ducking_strength * env_norm)[:, None]

    vocal_stereo = np.stack([vocal_np, vocal_np], axis=-1)
    mixed = vocal_stereo + bgm_np * bgm_gain * duck_curve

    m_peak = float(np.max(np.abs(mixed)))
    if m_peak > 0.96:
        mixed = mixed * (0.96 / m_peak)

    out_path = Path(out_master_wav)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), mixed, b_sr, subtype="PCM_16")
    return out_path
