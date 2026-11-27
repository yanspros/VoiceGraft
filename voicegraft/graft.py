# -*- coding: utf-8 -*-
"""
Stage 2: Cross-Speaker Prosody Grafting (IndexTTS-2 Timbre-Emotion Decoupling)
==============================================================================
Core Insight:
- Most creators want to keep 100% of their own vocal identity (`spk_audio`),
  but their self-recorded dry audio lacks the F0 pitch range, chest resonance,
  and punchy rhythm of professional narrators.
- Directly synthesizing a technical script with `IndexTTS-2` (`spk_audio` + `emo_audio`)
  transfers the viral narrator's prosody well, but `IndexTTS-2` often misreads Arabic
  years, decimals, or complex polyphones (e.g., reading "2026" as "二十二六").
- Solution (Prosody-Grafted Seed Generation):
  We use `IndexTTS-2` ONLY to synthesize a 7-second **Zero-Trap Anchor Prompt**
  (containing Chinese characters only, zero Arabic numbers or polyphone traps)
  by grafting a pitch-matched (within ±3 semitones) prosody reference (`emo_audio`, recommended `emo_alpha=0.50–0.55` to prevent vocal strain)
  onto the creator's own voice (`spk_audio`).
  The resulting `_cascade_ref.wav` serves as a super-charged reference prompt for
  `Qwen3-TTS-1.7B` in Stage 3!
"""
import os
import time
import wave
from pathlib import Path
from typing import Optional, Tuple
import requests

# A punchy, authoritative anchor text with ZERO Arabic numerals or ambiguous polyphones
DEFAULT_ANCHOR_PROMPT = (
    "一段十秒的干声录音，八个开源语音模型同台竞技！不看名字，先盲听三段，猜猜哪个是我本人，哪个是AI？"
)


class ProsodyGrafter:
    """
    Generates a prosody-grafted reference seed (`_cascade_ref.wav`) by injecting
    a benchmark narrator's emotion/cadence (`emo_audio`) into the user's own timbre (`spk_audio`)
    via an IndexTTS-2 endpoint.
    """

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        timeout_s: int = 180,
    ):
        self.base_url = (base_url or os.environ.get("VOICEGRAFT_BASE_URL", "http://127.0.0.1:8000")).rstrip("/")
        self.api_key = api_key if api_key is not None else os.environ.get("VOICEGRAFT_API_KEY", "")
        self.timeout_s = timeout_s

    def _headers(self) -> dict:
        h = {"Connection": "close"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        return h

    def build_grafted_seed(
        self,
        spk_audio_path: Path | str,
        emo_audio_path: Path | str,
        out_seed_wav: Path | str,
        anchor_text: str = DEFAULT_ANCHOR_PROMPT,
        emo_alpha: float = 0.55,
        seed: int = 1,
        max_retries: int = 4,
    ) -> Tuple[Path, str]:
        """
        Synthesize the grafted seed audio via `POST /indextts2/tts`.

        Returns:
            (Path to grafted seed wav, exact anchor prompt text for Stage 3)
        """
        spk_bytes = Path(spk_audio_path).read_bytes()
        emo_bytes = Path(emo_audio_path).read_bytes()
        out_path = Path(out_seed_wav)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        last_err = None
        for attempt in range(max_retries):
            try:
                r = requests.post(
                    f"{self.base_url}/indextts2/tts",
                    headers=self._headers(),
                    data={
                        "text": anchor_text,
                        "emo_alpha": emo_alpha,
                        "seed": seed + attempt,
                    },
                    files={
                        "spk_audio": ("spk.wav", spk_bytes, "audio/wav"),
                        "emo_audio": ("emo.wav", emo_bytes, "audio/wav"),
                    },
                    timeout=self.timeout_s,
                )
                r.raise_for_status()
                out_path.write_bytes(r.content)
                with wave.open(str(out_path), "rb") as w:
                    dur = w.getnframes() / float(w.getframerate())
                if dur >= 2.0:
                    return out_path, anchor_text
            except Exception as e:
                last_err = e
                time.sleep(2.0 * (attempt + 1))

        raise RuntimeError(f"Failed to generate prosody-grafted seed after {max_retries} attempts: {last_err}")
