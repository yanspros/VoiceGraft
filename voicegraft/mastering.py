# -*- coding: utf-8 -*-
"""
Stage 4: Broadcast Mastering Chain & Safe Breath Envelope Guard
===============================================================
Why standard FFmpeg `silenceremove` ruins TTS narration:
- Hard threshold gating (`silenceremove=-42dB`) clips unvoiced initial consonants
  (e.g., `b`, `p`, `s`, `sh` in Chinese words like "不看") and chops trailing modal
  particles (e.g., "了", "呢"), creating unnatural clicks and abrupt cutoffs.

How `BroadcastMasteringChain` fixes this (Pure-Math Studio Condenser Curve, 0 External Voiceprints):
1. Pure-Math Studio Condenser EQ & Dynamics (`profile="studio_condenser"` or `"studio_fir"`):
   - `highpass=f=85`: Cleans sub-bass plosive & room rumble.
   - `equalizer=f=130:t=q:w=1.2:g=1.2`: Restores warm chest fundamentals.
   - `equalizer=f=300:t=q:w=1.5:g=-3.0`: Removes 250–350Hz boxy bedroom resonance ("muffled blanket").
   - `equalizer=f=3300:t=q:w=1.4:g=-0.8`: Gentle de-harshing in the 3.2–3.4kHz ear-sensitive zone (never boost +2dB here!).
   - `treble=g=1.5:f=9500`: Restores studio condenser air without metallic sibilance.
   - Optional `studio_fir` mode: Pure-math linear-phase FIR (`scipy.signal.firwin2`) target studio condenser curve (zero phase smear, zero third-party vocal samples).
   - `acompressor=threshold=-20dB:ratio=2.0:attack=12:release=140:makeup=1.5`: Gentle broadcast leveling.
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
from scipy.signal import firwin2, oaconvolve, resample_poly


def _resolve_ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def apply_linear_phase_condenser_fir(sig: np.ndarray, sr: int, numtaps: int = 513) -> np.ndarray:
    """
    Pure-math linear-phase FIR response modeled on a classic large-diaphragm studio condenser curve.
    100% mathematical frequency shaping — uses zero third-party vocal recordings.
    """
    nyq = sr / 2.0
    # Anchor points (Hz -> dB): sub cut, chest warmth, 300Hz bedroom de-box, gentle 3.3kHz dip, 9.5kHz air shelf
    pts_hz = [0.0, 55.0, 85.0, 130.0, 220.0, 300.0, 500.0, 1800.0, 3300.0, 5500.0, 9500.0, 14500.0, nyq]
    pts_db = [-24.0, -8.0, -0.8, +1.2, -0.5, -3.0, -0.4, 0.0, -0.8, +0.3, +1.5, +1.0, 0.0]
    freqs = [min(1.0, max(0.0, f / nyq)) for f in pts_hz]
    # Ensure strictly non-decreasing normalized frequencies ending at 1.0
    clean_f, clean_g = [], []
    for f, db in zip(freqs, pts_db):
        if clean_f and f <= clean_f[-1]:
            continue
        clean_f.append(f)
        clean_g.append(10.0 ** (db / 20.0))
    if clean_f[-1] < 1.0:
        clean_f.append(1.0)
        clean_g.append(1.0)
    taps = firwin2(numtaps, clean_f, clean_g).astype(np.float32)
    return oaconvolve(sig.astype(np.float32), taps, mode="same").astype(np.float32)


class BroadcastMasteringChain:
    """Pure-CPU studio condenser vocal polisher and non-destructive silence boundary trimmer."""

    def __init__(
        self,
        atempo: float = 1.0,
        sample_rate: int = 48000,
        head_guard_s: float = 0.055,
        tail_guard_s: float = 0.095,
        profile: str = "studio_condenser",
        target_lufs: Optional[float] = -15.0,
        rms_threshold: float = 0.0028,
    ):
        self.atempo = atempo
        self.sample_rate = sample_rate
        self.head_guard_s = head_guard_s
        self.tail_guard_s = tail_guard_s
        self.profile = profile
        self.target_lufs = target_lufs
        self.rms_threshold = rms_threshold
        self.ffmpeg = _resolve_ffmpeg()

    def process_file(self, raw_wav: Path | str, out_wav: Path | str) -> Path:
        raw_wav = Path(raw_wav)
        out_wav = Path(out_wav)
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        tmp_wav = out_wav.with_suffix(".tmp.wav")

        af_parts = []
        if abs(self.atempo - 1.0) > 0.005:
            af_parts.append(f"atempo={self.atempo:.3f}")
        if self.profile == "studio_condenser":
            af_parts.extend([
                "highpass=f=85",
                "equalizer=f=130:t=q:w=1.2:g=1.2",
                "equalizer=f=300:t=q:w=1.5:g=-3.0",
                "equalizer=f=3300:t=q:w=1.4:g=-0.8",
                "treble=g=1.5:f=9500",
                "acompressor=threshold=-20dB:ratio=2.0:attack=12:release=140:makeup=1.5",
            ])
        elif self.profile == "studio_fir":
            # Linear-phase FIR shaping applied in Python below; gentle leveling only in FFmpeg
            af_parts.append("acompressor=threshold=-20dB:ratio=2.0:attack=12:release=140:makeup=1.5")
        else:
            af_parts.append("highpass=f=85")
        af = ",".join(af_parts)

        sr = self.sample_rate
        if self.ffmpeg:
            subprocess.run(
                [
                    self.ffmpeg, "-y", "-v", "error",
                    "-i", str(raw_wav),
                    "-af", af,
                    "-ar", str(sr),
                    "-ac", "1",
                    str(tmp_wav),
                ],
                check=True,
            )
            with wave.open(str(tmp_wav), "rb") as w:
                sig = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768.0
            tmp_wav.unlink(missing_ok=True)
            if self.profile == "studio_fir":
                sig = apply_linear_phase_condenser_fir(sig, sr)
        else:
            # Pure-Python fallback when ffmpeg is absent (supports WAV/FLAC via soundfile)
            sig, in_sr = sf.read(str(raw_wav), dtype="float32")
            if sig.ndim > 1:
                sig = np.mean(sig, axis=1).astype(np.float32)
            if in_sr != sr:
                sig = resample_poly(sig, sr, in_sr).astype(np.float32)
            if self.profile in ("studio_condenser", "studio_fir"):
                sig = apply_linear_phase_condenser_fir(sig, sr)

        win = int(0.010 * sr)
        n_win = max(1, len(sig) // win)
        rms = np.array([float(np.sqrt(np.mean(sig[i * win : (i + 1) * win] ** 2))) for i in range(n_win)])
        active_idx = np.where(rms > self.rms_threshold)[0]

        if len(active_idx) > 0:
            i_start = max(0, int(active_idx[0] * win - self.head_guard_s * sr))
            i_end = min(len(sig), int((active_idx[-1] + 1) * win + self.tail_guard_s * sr))
            sig = sig[i_start:i_end]

        # Loudness normalization toward target_lufs (active-speech RMS proxy + -1.5 dBFS peak ceiling)
        if self.target_lufs is not None and len(sig) > 0:
            active_rms = float(np.sqrt(np.mean(sig ** 2))) + 1e-8
            target_rms = 10.0 ** ((self.target_lufs - 1.5) / 20.0)
            gain = min(target_rms / active_rms, 0.84 / (float(np.max(np.abs(sig))) + 1e-8))
            sig = sig * float(gain)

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
