# -*- coding: utf-8 -*-
"""
Example 1 (Mode B / 方案 B): Graft a Viral Narrator's Prosody onto Your Own Voice
================================================================================
Keeps 100% of your own vocal identity (`my_voice.wav`), injects the dynamic F0
contour and punchy cadence of a viral narrator (`viral_video.mp4`) via Demucs +
IndexTTS-2 (`emo_alpha=0.85`), and cascades into Qwen3-TTS-1.7B for flawless
long-form Chinese narration.
"""
import json
from pathlib import Path
from voicegraft import GraftMode, VoiceGraftPipeline


def main():
    pipe = VoiceGraftPipeline()  # Reads VOICEGRAFT_BASE_URL & VOICEGRAFT_API_KEY from env

    # Step 1 & 2: Demucs vocal purification + IndexTTS-2 cross-speaker prosody grafting
    ref_seed_wav, prompt_text = pipe.prepare_reference_seed(
        mode=GraftMode.PROSODY_GRAFT,
        viral_media_path="path/to/viral_benchmark_video.mp4",
        my_voice_wav="path/to/my_dry_recording_10s.wav",
        work_dir="./work/mode_b_seed",
        slice_start_s=0.54,
        slice_end_s=9.00,
        emo_alpha=0.85,
    )
    print(f"[Mode B] Grafted Reference Seed: {ref_seed_wav}")

    # Step 3 & 4: Qwen3-TTS-1.7B batch synthesis + Broadcast Mastering
    script = json.loads(Path("examples/sample_script.json").read_text(encoding="utf-8"))
    lines = [(row["id"], row["spoken"]) for row in script]

    manifest = pipe.run_script_synthesis(
        lines=lines,
        ref_audio_path=ref_seed_wav,
        prompt_text=prompt_text,
        out_dir="./outputs/mode_b_narration",
        atempo=1.02,
    )
    print(f"[Mode B] Synthesized & mastered {len(manifest)} lines!")


if __name__ == "__main__":
    main()
