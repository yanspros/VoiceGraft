# -*- coding: utf-8 -*-
"""
VoiceGraft Backend Server Reference (FastAPI)
=============================================
Exposes the two HTTP endpoints consumed by `VoiceGraftPipeline`:
1. `POST /indextts2/tts` — Cross-speaker prosody grafting (`spk_audio` + `emo_audio` + `emo_alpha`)
2. `POST /qwen3tts/tts`  — High-fidelity LLM Zero-Shot TTS (`ref_audio` + `prompt_text` + `text`)

Usage on your GPU server:
  pip install fastapi uvicorn python-multipart
  uvicorn server.app_template:app --host 0.0.0.0 --port 8000
"""
import io
from typing import Optional
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

app = FastAPI(title="VoiceGraft Inference Backend", version="0.3.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "endpoints": ["/indextts2/tts", "/qwen3tts/tts"]}


@app.post("/indextts2/tts")
async def indextts2_tts(
    text: str = Form(..., description="Anchor text to synthesize"),
    emo_alpha: float = Form(0.55, description="Emotion/prosody injection weight (recommended 0.50 ~ 0.55)"),
    seed: int = Form(1, description="Random seed"),
    spk_audio: UploadFile = File(..., description="Creator's own dry voice WAV (timbre source)"),
    emo_audio: UploadFile = File(..., description="Demucs-purified viral vocal WAV (prosody source)"),
    authorization: Optional[str] = Header(None),
):
    """
    Reference contract for IndexTTS-2 Timbre-Prosody Decoupling inference.
    Bind this handler to your local `IndexTTS2.infer(spk_audio, emo_audio, text, emo_alpha=emo_alpha)` instance.
    """
    raise HTTPException(
        status_code=501,
        detail="Mount your IndexTTS-2 model instance here or point VOICEGRAFT_BASE_URL to your running GPU worker.",
    )


@app.post("/qwen3tts/tts")
async def qwen3tts_tts(
    text: str = Form(..., description="Target narration text to synthesize"),
    prompt_text: str = Form(..., description="Exact transcript of ref_audio"),
    seed: int = Form(1, description="Random seed"),
    ref_audio: UploadFile = File(..., description="Reference WAV (_cascade_ref.wav or Demucs pure vocal)"),
    authorization: Optional[str] = Header(None),
):
    """
    Reference contract for Qwen3-TTS-1.7B Zero-Shot inference.
    Bind this handler to your local `Qwen3TTS.infer(ref_audio, prompt_text, text, seed=seed)` instance.
    """
    raise HTTPException(
        status_code=501,
        detail="Mount your Qwen3-TTS-1.7B model instance here or point VOICEGRAFT_BASE_URL to your running GPU worker.",
    )
