# -*- coding: utf-8 -*-
"""
Example 2 (Mode C / 方案 C): Direct Studio Vocal Cloning from Noisy Viral Video
==============================================================================
Uses Meta's Hybrid Transformer Demucs (`htdemucs`) to strip 100% of background BGM
and game SFX from a benchmark video, slices at the quietest pause boundary, and
drives Qwen3-TTS-1.7B directly.
"""
import json
from pathlib import Path
from voicegraft import GraftMode, VoiceGraftPipeline


def main():
    pipe = VoiceGraftPipeline()

    # Step 1: Demucs neural stem purification + pause-boundary slicing
    ref_vocal_wav, prompt_text = pipe.prepare_reference_seed(
        mode=GraftMode.DIRECT_CLONE,
        viral_media_path="path/to/viral_benchmark_video.mp4",
        viral_prompt_text="赢下T1最大的功臣是谁？我就说一句，多兰不上桌，谁敢动筷子！首先BLG打T1时，确实竞技状态很好。",
        work_dir="./work/mode_c_seed",
        slice_start_s=0.54,
        slice_end_s=9.00,
    )
    print(f"[Mode C] Demucs Pure Vocal Reference: {ref_vocal_wav}")

    # Step 3 & 4: Qwen3-TTS-1.7B batch synthesis + Broadcast Mastering
    script = json.loads(Path("examples/sample_script.json").read_text(encoding="utf-8"))
    lines = [(row["id"], row["spoken"]) for row in script]

    manifest = pipe.run_script_synthesis(
        lines=lines,
        ref_audio_path=ref_vocal_wav,
        prompt_text=prompt_text,
        out_dir="./outputs/mode_c_narration",
        atempo=1.03,
    )
    print(f"[Mode C] Synthesized & mastered {len(manifest)} lines!")


if __name__ == "__main__":
    main()
