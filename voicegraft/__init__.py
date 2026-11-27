# -*- coding: utf-8 -*-
"""
VoiceGraft: High-Humanization Voice Grafting Pipeline
=====================================================
A 4-stage speech synthesis & voice grafting framework combining:
1. Neural Stem Purification (Meta htdemucs)
2. Cross-Speaker Prosody Grafting (IndexTTS-2 Timbre-Emotion Decoupling)
3. Cascaded LLM Zero-Shot Synthesis (Qwen3-TTS-1.7B)
4. Broadcast Mastering & Safe Breath Envelope Processing
"""

from .separator import DemucsStemSeparator, slice_at_clean_pause
from .graft import ProsodyGrafter, DEFAULT_ANCHOR_PROMPT
from .synthesizer import CascadedSynthesizer
from .mastering import (
    BroadcastMasteringChain,
    analyze_reference_audio,
    batch_polish_and_stitch_srt,
    compress_internal_pauses,
    mix_vocal_with_bgm,
)
from .pipeline import VoiceGraftPipeline, GraftMode

__version__ = "1.0.0"
__all__ = [
    "DemucsStemSeparator",
    "slice_at_clean_pause",
    "ProsodyGrafter",
    "DEFAULT_ANCHOR_PROMPT",
    "CascadedSynthesizer",
    "BroadcastMasteringChain",
    "analyze_reference_audio",
    "batch_polish_and_stitch_srt",
    "compress_internal_pauses",
    "mix_vocal_with_bgm",
    "VoiceGraftPipeline",
    "GraftMode",
]
