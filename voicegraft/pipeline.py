# -*- coding: utf-8 -*-
"""
VoiceGraft End-to-End Pipeline
==============================
Unifies the two validated High-Humanization Voice Grafting modes:

- `GraftMode.PROSODY_GRAFT` (方案 B — 本人音色嫁接爆款语气):
  1. Demucs (`htdemucs`) extracts a 100% pure vocal stem from the target viral video.
  2. `IndexTTS-2` (`spk_audio = my_voice`, `emo_audio = viral_pure_vocal`, `emo_alpha = 0.85`)
     synthesizes a 7s Zero-Trap Anchor Seed (`_cascade_ref.wav`).
  3. `Qwen3-TTS-1.7B` clones `_cascade_ref.wav` to synthesize all script lines with
     100% of the creator's own timbre + the viral narrator's punchy prosody + flawless Chinese pronunciation.
  4. `BroadcastMasteringChain` applies EQ, compression, and 55ms/95ms envelope padding.

- `GraftMode.DIRECT_CLONE` (方案 C — 爆款纯净干声直克):
  1. Demucs (`htdemucs`) extracts a 100% pure vocal stem from the target viral video
     and slices it at clean pause boundaries (`slice_at_clean_pause`).
  2. `Qwen3-TTS-1.7B` directly clones the studio-dry viral vocal to synthesize all script lines.
  3. `BroadcastMasteringChain` applies broadcast mastering.
"""
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .graft import DEFAULT_ANCHOR_PROMPT, ProsodyGrafter
from .mastering import BroadcastMasteringChain, mix_vocal_with_bgm
from .separator import DemucsStemSeparator, slice_at_clean_pause
from .synthesizer import CascadedSynthesizer


class GraftMode(str, Enum):
    PROSODY_GRAFT = "prosody_graft"  # Mode B: Creator's own timbre + Viral narrator's prosody
    DIRECT_CLONE = "direct_clone"    # Mode C: Direct cloning of Demucs-purified viral vocal


class VoiceGraftPipeline:
    """High-level orchestrator for the 4-stage VoiceGraft pipeline."""

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        device: Optional[str] = None,
    ):
        self.separator = DemucsStemSeparator(device=device)
        self.grafter = ProsodyGrafter(base_url=base_url, api_key=api_key)
        self.synthesizer = CascadedSynthesizer(base_url=base_url, api_key=api_key)

    def prepare_reference_seed(
        self,
        mode: GraftMode | str,
        viral_media_path: Path | str,
        work_dir: Path | str,
        my_voice_wav: Optional[Path | str] = None,
        viral_prompt_text: Optional[str] = None,
        slice_start_s: float = 0.4,
        slice_end_s: float = 8.8,
        emo_alpha: float = 0.85,
        anchor_text: str = DEFAULT_ANCHOR_PROMPT,
    ) -> Tuple[Path, str]:
        """
        Run Stage 1 (Demucs stem purification) and Stage 2 (Prosody Grafting or Pause Slicing)
        to produce the optimal `(ref_audio_path, prompt_text)` pair for Stage 3.
        """
        mode = GraftMode(mode)
        work_dir = Path(work_dir)
        sep_dir = work_dir / "01_demucs_stems"

        stems = self.separator.separate(
            media_path=viral_media_path,
            out_dir=sep_dir,
            max_duration_s=max(18.0, slice_end_s + 3.0),
        )

        sliced_viral_wav = sep_dir / "02_viral_clean_slice.wav"
        slice_at_clean_pause(
            vocal_wav=stems.vocal_24k_mono,
            out_wav=sliced_viral_wav,
            target_start_s=slice_start_s,
            target_end_s=slice_end_s,
        )

        if mode == GraftMode.PROSODY_GRAFT:
            if not my_voice_wav:
                raise ValueError("`my_voice_wav` is required for GraftMode.PROSODY_GRAFT (Mode B).")
            seed_wav = work_dir / "02_grafted_seed_cascade_ref.wav"
            return self.grafter.build_grafted_seed(
                spk_audio_path=my_voice_wav,
                emo_audio_path=sliced_viral_wav,
                out_seed_wav=seed_wav,
                anchor_text=anchor_text,
                emo_alpha=emo_alpha,
            )
        else:
            if not viral_prompt_text:
                raise ValueError("`viral_prompt_text` (exact transcript of the slice) is required for GraftMode.DIRECT_CLONE (Mode C).")
            return sliced_viral_wav, viral_prompt_text

    def run_script_synthesis(
        self,
        lines: List[Tuple[str, str]],
        ref_audio_path: Path | str,
        prompt_text: str,
        out_dir: Path | str,
        atempo: float = 1.03,
        seed: int = 1,
    ) -> List[Dict]:
        """
        Run Stage 3 (Qwen3-TTS-1.7B batch synthesis) + Stage 4 (Broadcast Mastering Chain).
        """
        out_dir = Path(out_dir)
        raw_dir = out_dir / "raw_24k"
        enh_dir = out_dir / "mastered_48k"

        manifest = self.synthesizer.synthesize_batch(
            lines=lines,
            ref_audio_path=ref_audio_path,
            prompt_text=prompt_text,
            out_dir=raw_dir,
            seed=seed,
        )

        master_chain = BroadcastMasteringChain(atempo=atempo)
        for item in manifest:
            raw_wav = Path(item["file"])
            enh_wav = enh_dir / raw_wav.name
            master_chain.process_file(raw_wav, enh_wav)
            item["mastered_file"] = str(enh_wav)

        return manifest
