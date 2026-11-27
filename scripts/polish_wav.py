# -*- coding: utf-8 -*-
"""
VoiceGraft 零显卡单文件声学洗音脚本 (polish_wav.py)
==================================================
- 纯 CPU 运行，无需 GPU、无需下载任何大模型权重，3 秒处理任意来源的 AI 配音 (.wav/.mp3/.m4a)
- 支持剪映、豆包、VoxCPM2、Qwen3-TTS、IndexTTS-2、Fish Speech 等导出的任意配音文件
- 核心原理（100% 纯数学滤波，绝不盗用任何第三方人声样本）：
  1. 去除 250–350Hz 卧室闷糊驻波 (-3.0dB)，补回 130Hz 胸腔暖度 (+1.2dB) 与 9.5kHz 空气感 (+1.5dB)
  2. 温和抑制 3.3kHz 刺耳电音齿音区 (-0.8dB)，绝不乱拉 +2dB 变金属声
  3. 10ms RMS (-51 dBFS) 非破坏性裁剪 + 强制保留 55ms 字头声母垫 + 95ms 字尾韵母衰减垫，杜绝吞字爆音
  4. 统一输出 48kHz / 16-bit PCM 棚录质感人声母带

用法：
  python scripts/polish_wav.py -i input.wav -o studio_out.wav
  python scripts/polish_wav.py -i input.mp3 -o studio_out.wav --profile studio_fir
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from voicegraft.mastering import BroadcastMasteringChain


def main():
    p = argparse.ArgumentParser(description="Zero-GPU 3-second studio condenser polisher for ANY AI voice audio.")
    p.add_argument("-i", "--input", required=True, help="Input audio (.wav/.mp3/.m4a)")
    p.add_argument("-o", "--output", required=True, help="Output 48kHz WAV path")
    p.add_argument("--profile", choices=["studio_condenser", "studio_fir", "clean"], default="studio_condenser")
    p.add_argument("--head-ms", type=float, default=55.0)
    p.add_argument("--tail-ms", type=float, default=95.0)
    p.add_argument("--target-lufs", type=float, default=-15.0)
    args = p.parse_args()

    chain = BroadcastMasteringChain(
        atempo=1.0,
        sample_rate=48000,
        head_guard_s=args.head_ms / 1000.0,
        tail_guard_s=args.tail_ms / 1000.0,
        profile=args.profile,
        target_lufs=args.target_lufs,
    )
    out = chain.process_file(args.input, args.output)
    print(f"[polish_wav] OK -> {out}")


if __name__ == "__main__":
    main()
