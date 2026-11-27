# -*- coding: utf-8 -*-
"""
Command-Line Interface for VoiceGraft (`voicegraft`)
====================================================
Examples:
  # 0. [ZERO GPU · 3s Pure CPU] Polish ANY TTS/Jianying/Doubao WAV into studio condenser quality
  voicegraft polish --input any_ai_voice.wav --output studio_polished.wav --profile studio_fir

  # 1. Separate pure vocal & lossless BGM from a media file
  voicegraft separate --input sample.mp4 --out-dir ./work/stems --duration 15

  # 2. Mode B (Advanced GPU backend): Graft pitch-matched prosody onto your own voice
  voicegraft run --mode prosody_graft --viral-media ref.mp4 --my-voice my_dry.wav \
      --script examples/sample_script.json --out-dir ./outputs/mode_b --emo-alpha 0.55
"""
import argparse
import json
import time
from pathlib import Path

from .mastering import BroadcastMasteringChain


def cmd_polish(args):
    t0 = time.perf_counter()
    chain = BroadcastMasteringChain(
        atempo=args.atempo,
        sample_rate=args.sample_rate,
        head_guard_s=args.head_ms / 1000.0,
        tail_guard_s=args.tail_ms / 1000.0,
        profile=args.profile,
        target_lufs=None if args.no_lufs else args.target_lufs,
    )
    out = chain.process_file(args.input, args.output)
    dt = time.perf_counter() - t0
    print(f"[VoiceGraft polish] Done in {dt:.2f}s (profile={args.profile}, {args.sample_rate}Hz) -> {out}")


def cmd_separate(args):
    from .separator import DemucsStemSeparator
    sep = DemucsStemSeparator(device=args.device)
    stems = sep.separate(
        media_path=args.input,
        out_dir=args.out_dir,
        max_duration_s=args.duration,
    )
    print(f"[VoiceGraft] Pure Vocal (24kHz mono) : {stems.vocal_24k_mono}")
    print(f"[VoiceGraft] Pure BGM   (44.1kHz st) : {stems.bgm_44k_stereo}")


def cmd_run(args):
    from .pipeline import VoiceGraftPipeline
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
        description="VoiceGraft: Zero-GPU Studio Vocal Polisher & High-Humanization Voice Pipeline",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_pol = sub.add_parser("polish", help="Pure-CPU 3s studio condenser polish + 55ms/95ms anti-chop envelope guard (works on ANY WAV/MP3)")
    p_pol.add_argument("--input", "-i", required=True, help="Input audio path (.wav/.mp3/.m4a from VoxCPM2/Qwen3/IndexTTS/Jianying/Doubao)")
    p_pol.add_argument("--output", "-o", required=True, help="Output polished 48kHz WAV path")
    p_pol.add_argument("--profile", choices=["studio_condenser", "studio_fir", "clean"], default="studio_condenser", help="Pure-math EQ or linear-phase FIR studio condenser profile")
    p_pol.add_argument("--atempo", type=float, default=1.0, help="Tempo factor (default: 1.0)")
    p_pol.add_argument("--sample-rate", type=int, default=48000, help="Output sample rate (default: 48000)")
    p_pol.add_argument("--head-ms", type=float, default=55.0, help="Consonant head guard padding in ms (default: 55)")
    p_pol.add_argument("--tail-ms", type=float, default=95.0, help="Vowel tail decay guard padding in ms (default: 95)")
    p_pol.add_argument("--target-lufs", type=float, default=-15.0, help="Target loudness proxy in LUFS (default: -15.0)")
    p_pol.add_argument("--no-lufs", action="store_true", help="Disable loudness normalization")
    p_pol.set_defaults(func=cmd_polish)

    p_sep = sub.add_parser("separate", help="Separate pure human vocal & lossless BGM via htdemucs")
    p_sep.add_argument("--input", required=True, help="Input video/audio path (.mp4/.wav)")
    p_sep.add_argument("--out-dir", required=True, help="Output directory for separated stems")
    p_sep.add_argument("--duration", type=float, default=15.0, help="Max duration in seconds (default: 15.0)")
    p_sep.add_argument("--device", default=None, help="Torch device (cuda or cpu)")
    p_sep.set_defaults(func=cmd_separate)

    p_run = sub.add_parser("run", help="Run end-to-end VoiceGraft pipeline (requires GPU TTS server)")
    p_run.add_argument("--mode", choices=["prosody_graft", "direct_clone"], default="prosody_graft")
    p_run.add_argument("--viral-media", required=True, help="Reference prosody video/audio file")
    p_run.add_argument("--my-voice", default=None, help="Creator's own dry voice WAV (required for prosody_graft)")
    p_run.add_argument("--viral-prompt", default=None, help="Transcript of reference slice (research-only direct_clone)")
    p_run.add_argument("--script", required=True, help="JSON script file containing [{'id': 'n01', 'spoken': '...'}]")
    p_run.add_argument("--out-dir", required=True, help="Output directory")
    p_run.add_argument("--slice-start", type=float, default=0.54, help="Reference slice start seconds")
    p_run.add_argument("--slice-end", type=float, default=9.00, help="Reference slice end seconds")
    p_run.add_argument("--emo-alpha", type=float, default=0.55, help="IndexTTS-2 emotion injection weight (recommended 0.50-0.55)")
    p_run.add_argument("--atempo", type=float, default=1.0, help="Broadcast tempo factor (default: 1.0)")
    p_run.add_argument("--seed", type=int, default=1, help="Random seed")
    p_run.add_argument("--base-url", default=None, help="TTS server base URL (or env VOICEGRAFT_BASE_URL)")
    p_run.add_argument("--api-key", default=None, help="TTS server API key (or env VOICEGRAFT_API_KEY)")
    p_run.add_argument("--device", default=None, help="Demucs torch device")
    p_run.set_defaults(func=cmd_run)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
