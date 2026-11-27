---
name: voicegraft
description: AI 配音去 AI 味、参考音质检、防吞字停顿压缩、批量拼接导 SRT 字幕与跨说话人韵律嫁接（Mode B）全流程技能包。当用户要检测干声参考音质量、批量洗去 AI 配音塑料味、压缩呆板停顿并生成剪映 SRT 字幕，或在本地 GPU 上把高能解说韵律嫁接到本人音色时激活。
---

# VoiceGraft · AI 配音质检、防吞字精修与音色嫁接技能包

本 Skill 覆盖普通创作者（纯 CPU 零显卡）与专业创作者（本地 GPU 韵律嫁接）两条完整可运行链路。

## 能力 1｜参考音 4 项声学体检 + 黄金干声导出（纯 CPU）
在把任何干声喂给 IndexTTS / VoxCPM / Qwen3-TTS / 豆包克隆前，先做客观声学体检（检测房间底噪 SNR、微信/低码率高频截断、低频喷麦削波、200–380Hz 卧室闷糊）：

```bash
voicegraft check -i my_recording.wav --export-clean my_golden_ref_48k.wav
```

- 判分标准：
  - `snr_db < 24`：房间底噪超标（关空调/风扇重录）；
  - `hi_vs_mid_db < -33.5`：高频严重缺失（疑似微信转发压缩，务必换手机原录音）；
  - `sub_vs_mid_db > -20` 或 `clip_count > 10`：离麦太近有喷麦或破音；
  - `box_vs_mid_db > +0.8`：卧室闷糊过重，导出 `--export-clean` 可自动洗净并补齐首尾 `0.35s` 干净空白。

## 能力 2｜AI 配音去塑料味 + 砍呆滞长停顿（绝不吞字）+ 批量拼接导 `.srt`（纯 CPU）
解决剪映“一键删气口”咔嚓吞掉 `b/p/t/s` 字头、几十条碎配音逐句拉间隔太慢、以及前后音量忽大忽小三大痛点：

```bash
# 单条长配音：棚录洗音 + 把句中 >320ms 的呆滞死寂压缩到 150ms（强制保留 55ms 字头 + 95ms 字尾呼吸垫）
voicegraft polish -i raw_narration.wav -o studio_out.wav --compress-pauses

# 批量 2~50 条分句 WAV：统一洗音拉平音量 + 压缩呆滞停顿 + 拼成一条 48kHz 成片 WAV + 生成精准时间轴 SRT
voicegraft batch -i ./clips_folder -o ./out_master --gap 0.18 --captions script_lines.txt
```

## 能力 3｜跨说话人韵律嫁接 Mode B（保留 100% 本人音色，注入高能解说节奏）
适合有本地 NVIDIA 显卡（或远端 GPU 推理端）的创作者，彻底治好本人干声直克“像念经”的毛病：

1. 启动本地 GPU 推理适配端（设置 `INDEXTTS2_MODEL_DIR` 与 `QWEN3TTS_MODEL_DIR`）：
   ```bash
   uvicorn server.app_template:app --host 0.0.0.0 --port 8000
   ```
2. 执行 4 阶段自动化流水线（`Demucs 提纯` → `IndexTTS-2 无数字陷阱 7s 嫁接种子 emo_alpha=0.55` → `Qwen3-TTS-1.7B 批量防错字合成` → `48kHz 母带防吞字精修`）：
   ```bash
   voicegraft run \
     --mode prosody_graft \
     --viral-media pitch_matched_ref.mp4 \
     --my-voice my_golden_ref_48k.wav \
     --script examples/sample_script.json \
     --emo-alpha 0.55 \
     --out-dir ./outputs/mode_b
   ```

## 合规铁律
1. 公开内容严格只使用创作者**本人音色**（Mode B），严禁未经授权克隆第三方声音商用。
2. 发布时主动勾选平台原生“AI 生成/合成内容”标识。
