# -*- coding: utf-8 -*-
"""
Example 3: 1:1 Viral Video Voice & Lossless BGM Replication
===========================================================
Demonstrates how to verify zero-shot voice cloning quality against a noisy original
video by:
1. Separating the original video into `01_demucs_pure_vocal.wav` and `01_demucs_pure_bgm.wav`.
2. Cloning the pure vocal with `Qwen3-TTS-1.7B` on the original transcript.
3. Re-mixing the synthesized vocal with the lossless stereo BGM using dynamic envelope ducking.
"""
from pathlib import Path
from voicegraft import (
    BroadcastMasteringChain,
    CascadedSynthesizer,
    DemucsStemSeparator,
    mix_vocal_with_bgm,
    slice_at_clean_pause,
)


def replicate_1to1(
    video_path: str,
    ref_slice_bounds: tuple[float, float],
    ref_prompt_text: str,
    full_script_text: str,
    out_dir: str = "./outputs/replicate_1to1",
):
    out = Path(out_dir)
    sep = DemucsStemSeparator()
    stems = sep.separate(video_path, out / "stems", max_duration_s=15.0)

    ref_wav = out / "stems" / "ref_slice.wav"
    slice_at_clean_pause(
        stems.vocal_24k_mono,
        ref_wav,
        target_start_s=ref_slice_bounds[0],
        target_end_s=ref_slice_bounds[1],
    )

    synth = CascadedSynthesizer()
    raw_tts_wav = out / "synth_raw.wav"
    synth.synthesize_one(
        text=full_script_text,
        ref_audio_path=ref_wav,
        prompt_text=ref_prompt_text,
        out_wav_path=raw_tts_wav,
    )

    master_chain = BroadcastMasteringChain(atempo=1.02)
    dry_master_wav = out / "08_replicated_dry_vocal.wav"
    master_chain.process_file(raw_tts_wav, dry_master_wav)

    final_mix_wav = out / "09_replicated_with_lossless_bgm.wav"
    mix_vocal_with_bgm(
        vocal_wav=dry_master_wav,
        bgm_stereo_wav=stems.bgm_44k_stereo,
        out_master_wav=final_mix_wav,
        target_duration_s=15.0,
    )
    print(f"[1:1 Replication Complete] -> {final_mix_wav}")


if __name__ == "__main__":
    print("Import `replicate_1to1` or pass your benchmark video path to run a 1:1 replication test.")
