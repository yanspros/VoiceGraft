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


def compress_internal_pauses(
    sig: np.ndarray,
    sr: int,
    max_pause_s: float = 0.32,
    target_pause_s: float = 0.15,
    head_guard_s: float = 0.055,
    tail_guard_s: float = 0.095,
    rms_threshold: float = 0.0040,
) -> tuple[np.ndarray, int, float]:
    """
    Compress awkward long dead pauses (> max_pause_s) inside an AI narration clip down to
    a natural human breath gap (target_pause_s), while strictly preserving 55ms initial
    consonant guards + 95ms trailing decay guards and smooth 18ms cosine crossfades.
    Returns (processed_sig, pauses_compressed_count, seconds_saved).
    """
    if len(sig) < int(0.4 * sr):
        return sig, 0, 0.0
    win = max(1, int(0.010 * sr))
    n_win = len(sig) // win
    if n_win < 10:
        return sig, 0, 0.0
    rms = np.array([float(np.sqrt(np.mean(sig[i * win : (i + 1) * win] ** 2))) for i in range(n_win)])
    is_silent = rms <= rms_threshold

    # Find contiguous silent runs strictly inside speech boundaries
    active_idx = np.where(~is_silent)[0]
    if len(active_idx) == 0:
        return sig, 0, 0.0
    first_act, last_act = int(active_idx[0]), int(active_idx[-1])

    max_w = int(round(max_pause_s / 0.010))
    head_w = int(round(head_guard_s / 0.010))
    tail_w = int(round(tail_guard_s / 0.010))
    min_keep_w = int(round(target_pause_s / 0.010))

    runs = []
    i = first_act
    while i <= last_act:
        if is_silent[i]:
            j = i
            while j <= last_act and is_silent[j]:
                j += 1
            run_len = j - i
            if run_len >= max_w and run_len > (tail_w + head_w + 2):
                cut_start = (i + tail_w) * win
                cut_end = (j - head_w) * win
                keep_mid = max(0, int((target_pause_s - head_guard_s - tail_guard_s) * sr))
                if cut_end - cut_start > keep_mid + int(0.04 * sr):
                    runs.append((cut_start, cut_end, keep_mid))
            i = j
        else:
            i += 1

    if not runs:
        return sig, 0, 0.0

    xfade = max(1, int(0.018 * sr))
    pieces = []
    cursor = 0
    removed = 0
    for c_start, c_end, keep_mid in runs:
        left = sig[cursor:c_start].copy()
        if len(left) > xfade:
            left[-xfade:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, xfade, dtype=np.float32)))
        pieces.append(left)
        if keep_mid > 0:
            pieces.append(np.zeros(keep_mid, dtype=np.float32))
        cursor = c_end
        removed += (c_end - c_start) - keep_mid

    tail_seg = sig[cursor:].copy()
    if len(tail_seg) > xfade:
        tail_seg[:xfade] *= 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, xfade, dtype=np.float32)))
    pieces.append(tail_seg)
    out = np.concatenate(pieces).astype(np.float32)
    return out, len(runs), round(removed / float(sr), 3)


def analyze_reference_audio(wav_path: Path | str) -> dict:
    """
    Calibrated 4-check acoustic health audit for Zero-Shot TTS reference audio:
    1. Room noise floor / SNR (dB)
    2. High-frequency integrity (detects WeChat / low-bitrate compression cutoff)
    3. Sub-80Hz plosive rumble & clipping count
    4. 200-380Hz bedroom boxy resonance
    """
    sig, sr = sf.read(str(wav_path), dtype="float32")
    if sig.ndim > 1:
        sig = np.mean(sig, axis=1)
    dur = len(sig) / float(sr)
    w = max(1, int(0.050 * sr))
    n_w = max(1, len(sig) // w)
    rms_arr = np.array([float(np.sqrt(np.mean(sig[i * w : (i + 1) * w] ** 2))) + 1e-8 for i in range(n_w)])
    db_arr = 20.0 * np.log10(rms_arr)
    speech_db = float(np.percentile(db_arr, 85))
    noise_db = float(np.percentile(db_arr, 10))
    snr_db = speech_db - noise_db
    clip_count = int(np.sum(np.abs(sig) >= 0.985))

    nfft = 4096
    hop = 2048
    win = np.hanning(nfft)
    psd = np.zeros(nfft // 2 + 1, dtype=np.float64)
    active_thresh = 10.0 ** ((speech_db - 18.0) / 20.0)
    cnt = 0
    for i in range(0, max(1, len(sig) - nfft), hop):
        seg = sig[i : i + nfft]
        if len(seg) == nfft and float(np.sqrt(np.mean(seg ** 2))) >= active_thresh:
            psd += np.abs(np.fft.rfft(seg * win)) ** 2
            cnt += 1
    if cnt == 0:
        pad = np.pad(sig[:nfft], (0, max(0, nfft - len(sig))))
        psd = np.abs(np.fft.rfft(pad * win)) ** 2

    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    mid_e = float(np.sum(psd[(freqs >= 300) & (freqs <= 3000)])) + 1e-12
    hi_e = float(np.sum(psd[(freqs >= 7500) & (freqs <= min(16000, sr / 2.0 - 200))])) + 1e-12
    box_e = float(np.sum(psd[(freqs >= 200) & (freqs <= 380)])) + 1e-12
    sub_e = float(np.sum(psd[(freqs >= 15) & (freqs <= 80)])) + 1e-12

    hi_vs_mid = float(10.0 * np.log10(hi_e / mid_e))
    box_vs_mid = float(10.0 * np.log10(box_e / mid_e))
    sub_vs_mid = float(10.0 * np.log10(sub_e / mid_e))

    score = 100
    checks = {}
    if snr_db >= 32:
        checks["noise"] = {"status": "pass", "snr_db": round(snr_db, 1), "label": "房间安静合格"}
    elif snr_db >= 24:
        score -= 12
        checks["noise"] = {"status": "warn", "snr_db": round(snr_db, 1), "label": "有轻微环境底噪"}
    else:
        score -= 28
        checks["noise"] = {"status": "fail", "snr_db": round(snr_db, 1), "label": "空调/风扇底噪超标"}

    if hi_vs_mid >= -29.5:
        checks["compression"] = {"status": "pass", "hi_vs_mid_db": round(hi_vs_mid, 1), "label": "高频保留完整"}
    elif hi_vs_mid >= -33.5:
        score -= 10
        checks["compression"] = {"status": "warn", "hi_vs_mid_db": round(hi_vs_mid, 1), "label": "高频偏暗，疑似轻度压缩"}
    else:
        score -= 26
        checks["compression"] = {"status": "fail", "hi_vs_mid_db": round(hi_vs_mid, 1), "label": "高频严重缺失，疑似微信/低码率压缩"}

    if clip_count > 10 or sub_vs_mid > -20.0:
        score -= 22
        checks["plosive"] = {"status": "fail", "clip_count": clip_count, "sub_vs_mid_db": round(sub_vs_mid, 1), "label": "爆音削波或低频喷麦严重"}
    elif sub_vs_mid > -28.0:
        score -= 8
        checks["plosive"] = {"status": "warn", "clip_count": clip_count, "sub_vs_mid_db": round(sub_vs_mid, 1), "label": "有轻微低频喷麦"}
    else:
        checks["plosive"] = {"status": "pass", "clip_count": clip_count, "sub_vs_mid_db": round(sub_vs_mid, 1), "label": "动态健康无喷麦破音"}

    if box_vs_mid <= -0.5:
        checks["boxiness"] = {"status": "pass", "box_vs_mid_db": round(box_vs_mid, 1), "label": "声音清透无闷糊"}
    elif box_vs_mid <= 0.8:
        score -= 8
        checks["boxiness"] = {"status": "warn", "box_vs_mid_db": round(box_vs_mid, 1), "label": "略带室内闷感"}
    else:
        score -= 20
        checks["boxiness"] = {"status": "fail", "box_vs_mid_db": round(box_vs_mid, 1), "label": "卧室闷糊驻波明显"}

    if dur < 4.5 or dur > 22.0:
        score -= 8

    return {
        "file": str(wav_path),
        "sample_rate": sr,
        "duration_s": round(dur, 2),
        "score": max(10, min(100, score)),
        "checks": checks,
    }


def _fmt_srt_time(sec: float) -> str:
    ms = max(0, int(round(sec * 1000)))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def batch_polish_and_stitch_srt(
    input_files: list[Path | str],
    out_dir: Path | str,
    gap_s: float = 0.18,
    compress_pauses: bool = True,
    profile: str = "studio_condenser",
    captions: Optional[list[str]] = None,
) -> dict:
    """
    Batch-polish multiple AI voice clips, compress awkward dead pauses without chopping
    consonants, level loudness consistently, stitch into one 48kHz master WAV, and write
    a frame-accurate .srt subtitle timeline.
    """
    out_dir = Path(out_dir)
    clips_dir = out_dir / "polished_clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    chain = BroadcastMasteringChain(
        profile=profile,
        compress_pauses=compress_pauses,
    )
    sr = chain.sample_rate
    gap = np.zeros(max(0, int(gap_s * sr)), dtype=np.float32)

    stitched_parts = []
    srt_lines = []
    cursor_s = 0.0
    total_pauses = 0
    total_saved = 0.0

    for idx, src in enumerate(input_files, start=1):
        src_p = Path(src)
        clip_out = clips_dir / f"{src_p.stem}_studio.wav"
        chain.process_file(src_p, clip_out)
        total_pauses += chain.last_pauses_compressed
        total_saved += chain.last_seconds_saved

        sig, _ = sf.read(str(clip_out), dtype="float32")
        dur_s = len(sig) / float(sr)
        start_s = cursor_s
        end_s = cursor_s + dur_s
        text = captions[idx - 1] if (captions and idx - 1 < len(captions) and captions[idx - 1].strip()) else src_p.stem
        srt_lines.append(f"{idx}\n{_fmt_srt_time(start_s)} --> {_fmt_srt_time(end_s)}\n{text}\n")

        stitched_parts.append(sig)
        if idx < len(input_files) and len(gap) > 0:
            stitched_parts.append(gap)
            cursor_s = end_s + gap_s
        else:
            cursor_s = end_s

    stitched_wav = out_dir / "stitched_master_48k.wav"
    stitched_srt = out_dir / "stitched_timeline.srt"
    full = np.concatenate(stitched_parts) if stitched_parts else np.zeros(1, dtype=np.float32)
    sf.write(str(stitched_wav), np.clip(full, -0.999, 0.999), sr, subtype="PCM_16")
    stitched_srt.write_text("\n".join(srt_lines), encoding="utf-8")

    return {
        "clip_count": len(input_files),
        "stitched_wav": str(stitched_wav),
        "stitched_srt": str(stitched_srt),
        "total_duration_s": round(cursor_s, 2),
        "pauses_compressed": total_pauses,
        "seconds_saved": round(total_saved, 2),
    }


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
        compress_pauses: bool = False,
        max_pause_s: float = 0.32,
        target_pause_s: float = 0.15,
        pad_silence_s: float = 0.0,
    ):
        self.atempo = atempo
        self.sample_rate = sample_rate
        self.head_guard_s = head_guard_s
        self.tail_guard_s = tail_guard_s
        self.profile = profile
        self.target_lufs = target_lufs
        self.rms_threshold = rms_threshold
        self.compress_pauses = compress_pauses
        self.max_pause_s = max_pause_s
        self.target_pause_s = target_pause_s
        self.pad_silence_s = pad_silence_s
        self.last_pauses_compressed = 0
        self.last_seconds_saved = 0.0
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

        self.last_pauses_compressed = 0
        self.last_seconds_saved = 0.0
        if self.compress_pauses and len(sig) > 0:
            sig, self.last_pauses_compressed, self.last_seconds_saved = compress_internal_pauses(
                sig,
                sr,
                max_pause_s=self.max_pause_s,
                target_pause_s=self.target_pause_s,
                head_guard_s=self.head_guard_s,
                tail_guard_s=self.tail_guard_s,
            )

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

        if self.pad_silence_s > 0.0:
            pad = np.zeros(int(self.pad_silence_s * sr), dtype=np.float32)
            sig = np.concatenate([pad, sig, pad])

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
