# -*- coding: utf-8 -*-
"""
VoiceGraft Local GPU Inference Adapter (FastAPI)
================================================
Runnable FastAPI adapter connecting local open-source IndexTTS-2 and Qwen3-TTS-1.7B
checkpoints to `VoiceGraftPipeline` (Mode B prosody grafting & Stage 3 synthesis).

Quickstart on a GPU machine:
  pip install fastapi uvicorn python-multipart soundfile
  # Configure local weights (or install indextts / qwen-tts in your GPU env):
  export INDEXTTS2_MODEL_DIR="/path/to/IndexTTS-2/checkpoints"
  export QWEN3TTS_MODEL_DIR="/path/to/Qwen3-TTS-12Hz-1.7B-Base"
  uvicorn server.app_template:app --host 0.0.0.0 --port 8000
"""
import io
import os
import tempfile
from pathlib import Path
from typing import Optional

import soundfile as sf
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

app = FastAPI(title="VoiceGraft Inference Backend", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_INDEXTTS_MODEL = None
_QWEN3_MODEL = None
_API_KEY = os.environ.get("VOICEGRAFT_API_KEY", "").strip()


def _check_auth(authorization: Optional[str]):
    if _API_KEY and authorization != f"Bearer {_API_KEY}":
        raise HTTPException(status_code=401, detail="Invalid bearer token.")


def _get_indextts():
    global _INDEXTTS_MODEL
    if _INDEXTTS_MODEL is not None:
        return _INDEXTTS_MODEL
    model_dir = os.environ.get("INDEXTTS2_MODEL_DIR", "").strip()
    if not model_dir:
        raise HTTPException(
            status_code=503,
            detail="Set INDEXTTS2_MODEL_DIR to your local IndexTTS-2 checkpoints folder and install `indextts`.",
        )
    try:
        from indextts.infer_v2 import IndexTTS2
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Install upstream IndexTTS-2 package in this GPU environment first ({exc}).",
        )
    cfg = str(Path(model_dir) / "config.yaml")
    _INDEXTTS_MODEL = IndexTTS2(cfg_path=cfg, model_dir=model_dir, use_fp16=True)
    return _INDEXTTS_MODEL


def _get_qwen3():
    global _QWEN3_MODEL
    if _QWEN3_MODEL is not None:
        return _QWEN3_MODEL
    model_dir = os.environ.get("QWEN3TTS_MODEL_DIR", "").strip()
    if not model_dir:
        raise HTTPException(
            status_code=503,
            detail="Set QWEN3TTS_MODEL_DIR to your local Qwen3-TTS-1.7B checkpoint folder and install `qwen-tts`.",
        )
    try:
        import torch
        from qwen_tts import Qwen3TTSModel
    except ImportError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Install upstream `qwen-tts` package in this GPU environment first ({exc}).",
        )
    _QWEN3_MODEL = Qwen3TTSModel.from_pretrained(
        model_dir,
        device_map="cuda:0",
        dtype=torch.bfloat16,
    )
    return _QWEN3_MODEL


@app.get("/health")
def health():
    return {
        "status": "ok",
        "version": "1.0.0",
        "indextts2_configured": bool(os.environ.get("INDEXTTS2_MODEL_DIR", "").strip()),
        "qwen3tts_configured": bool(os.environ.get("QWEN3TTS_MODEL_DIR", "").strip()),
        "endpoints": ["/indextts2/tts", "/qwen3tts/tts"],
    }


@app.post("/indextts2/tts")
async def indextts2_tts(
    text: str = Form(..., description="Zero-trap anchor text to synthesize"),
    emo_alpha: float = Form(0.55, description="Prosody injection weight (recommended 0.50-0.55)"),
    seed: int = Form(1, description="Random seed"),
    spk_audio: UploadFile = File(..., description="Creator's own dry voice WAV"),
    emo_audio: UploadFile = File(..., description="Demucs-purified prosody reference WAV"),
    authorization: Optional[str] = Header(None),
):
    _check_auth(authorization)
    model = _get_indextts()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        spk_p = td_p / "spk.wav"
        emo_p = td_p / "emo.wav"
        out_p = td_p / "out.wav"
        spk_p.write_bytes(await spk_audio.read())
        emo_p.write_bytes(await emo_audio.read())
        model.infer(
            spk_audio_prompt=str(spk_p),
            text=text,
            output_path=str(out_p),
            emo_audio_prompt=str(emo_p),
            emo_alpha=float(emo_alpha),
            use_random=False,
        )
        return Response(content=out_p.read_bytes(), media_type="audio/wav")


@app.post("/qwen3tts/tts")
async def qwen3tts_tts(
    text: str = Form(..., description="Target narration text to synthesize"),
    prompt_text: str = Form(..., description="Exact transcript of ref_audio"),
    seed: int = Form(1, description="Random seed"),
    ref_audio: UploadFile = File(..., description="Reference WAV (_cascade_ref.wav)"),
    authorization: Optional[str] = Header(None),
):
    _check_auth(authorization)
    model = _get_qwen3()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        ref_p = td_p / "ref.wav"
        ref_p.write_bytes(await ref_audio.read())
        wavs, sr = model.generate_voice_clone(
            text=text,
            language="Chinese",
            ref_audio=str(ref_p),
            ref_text=prompt_text,
        )
        buf = io.BytesIO()
        sf.write(buf, wavs[0], sr, format="WAV", subtype="PCM_16")
        return Response(content=buf.getvalue(), media_type="audio/wav")
