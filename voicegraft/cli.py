# -*- coding: utf-8 -*-
"""
Command-Line Interface for VoiceGraft (`voicegraft`)
====================================================
Examples:
  # 1. Separate pure vocal & lossless BGM from a benchmark video
  voicegraft separate --input viral.mp4 --out-dir ./work/stems --duration 15

  # 2. Mode B: Graft viral narrator's prosody onto your own voice and synthesize a script
  voicegraft run --mode prosody_graft --viral-media viral.mp4 --my-voice my_dry.wav \
      --script examples/sample_script.json --out-dir ./outputs/mode_b

  # 3. Mode C: Clone Demucs-purified viral vocal directly and synthesize a script
  voicegraft run --mode direct_clone --viral-media viral.mp4 \
      --viral-prompt "赢下T1最大的功臣是谁？我就说一句，多兰不上桌，谁敢动筷子！" \
      --script examples/sample_script.json --out-dir ./outputs/mode_c
"""
import argparse
import json
from pathlib import Path

from .pipeline import GraftMode, VoiceGraftPipeline
from .separator import DemucsStemSeparator


def cmd_separate(args):
    sep = DemucsStemSeparator(device=args.device)
    stems = sep.separate(
        media_path=args.input,
        out_dir=args.out_dir,
        max_duration_s=args.duration,
    )
    print(f"[VoiceGraft] Pure Vocal (24kHz mono) : {stems.vocal_24k_mono}")
    print(f"[VoiceGraft] Pure BGM   (44.1kHz st) : {stems.bgm_44k_stereo}")


def cmd_run(args):
    pipe = VoiceGraftPipeline(
        base_url=args.base_url,
        api_key=args.api_key,
        device=args.device,
    )
    out_dir = Path(args.out_dir)
    ref_wav, prompt_text = pipe.prepare_reference_seed(
        mode=args.mode,
        viral_media_path=args.viral_media,
        work_dir=out_dir / "seed_work",
        my_voice_wav=args.my_voice,
        viral_prompt_text=args.viral_prompt,
        slice_start_s=args.slice_start,
        slice_end_s=args.slice_end,
        emo_alpha=args.emo_alpha,
    )
    print(f"[VoiceGraft] Reference Seed Ready: {ref_wav} | prompt={prompt_text!r}")

    script_data = json.loads(Path(args.script).read_text(encoding="utf-8"))
    lines = [(item["id"], item["spoken"]) for item in script_data]
    manifest = pipe.run_script_synthesis(
        lines=lines,
        ref_audio_path=ref_wav,
        prompt_text=prompt_text,
        out_dir=out_dir,
        atempo=args.atempo,
        seed=args.seed,
    )
    print(f"[VoiceGraft] Completed {len(manifest)} lines -> {out_dir / 'mastered_48k'}")


def main():
    parser = argparse.ArgumentParser(
        prog="voicegraft",
        description="VoiceGraft: High-Humanization Voice Grafting Pipeline (Demucs + IndexTTS-2 + Qwen3-TTS)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_sep = sub.add_parser("separate", help="Separate pure human vocal & lossless BGM via htdemucs")
    p_sep.add_argument("--input", required=True, help="Input video/audio path (.mp4/.wav)")
    p_sep.add_argument("--out-dir", required=True, help="Output directory for separated stems")
    p_sep.add_argument("--duration", type=float, default=15.0, help="Max duration in seconds (default: 15.0)")
    p_sep.add_argument("--device", default=None, help="Torch device (cuda or cpu)")
    p_sep.set_defaults(func=cmd_separate)

    p_run = sub.add_parser("run", help="Run end-to-end VoiceGraft pipeline (Mode B or Mode C)")
    p_run.add_argument("--mode", choices=[m.value for m in GraftMode], default="prosody_graft")
    p_run.add_argument("--viral-media", required=True, help="Benchmark viral video/audio file")
    p_run.add_argument("--my-voice", default=None, help="Creator's own dry voice WAV (required for prosody_graft)")
    p_run.add_argument("--viral-prompt", default=None, help="Transcript of viral slice (required for direct_clone)")
    p_run.add_argument("--script", required=True, help="JSON script file containing [{'id': 'n01', 'spoken': '...'}]")
    p_run.add_argument("--out-dir", required=True, help="Output directory")
    p_run.add_argument("--slice-start", type=float, default=0.54, help="Reference slice start seconds")
    p_run.add_argument("--slice-end", type=float, default=9.00, help="Reference slice end seconds")
    p_run.add_argument("--emo-alpha", type=float, default=0.85, help="IndexTTS-2 emotion injection weight (0.0-1.0)")
    p_run.add_argument("--atempo", type=float, default=1.03, help="Broadcast tempo factor (default: 1.03)")
    p_run.add_argument("--seed", type=int, default=1, help="Random seed")
    p_run.add_argument("--base-url", default=None, help="TTS server base URL (or env VOICEGRAFT_BASE_URL)")
    p_run.add_argument("--api-key", default=None, help="TTS server API key (or env VOICEGRAFT_API_KEY)")
    p_run.add_argument("--device", default=None, help="Demucs torch device")
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
