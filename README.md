# VoiceGraft v1.1 🎙️🧬

**浏览器纯本地 48kHz AI 神经网络降噪（DeepFilterNet3）+ 参考音 10 秒体检 + 防吞字砍呆滞停顿 + 批量拼接导 `.srt` + 跨说话人韵律嫁接**  
*In-Browser 48kHz DeepFilterNet3 Neural Speech Enhancement + Batch AI Narration Cutter & SRT Stitcher + Reference Audio Health Inspector + 4-Stage Prosody Grafting Pipeline*

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Online Studio](https://img.shields.io/badge/Web_Studio-本地AI降噪与洗音台-C8521A.svg)](https://yanspros.github.io/VoiceGraft/)
[![DeepFilterNet3](https://img.shields.io/badge/Neural_Denoise-DeepFilterNet3_48kHz_WASM-1B6B52.svg)](https://yanspros.github.io/VoiceGraft/)
[![Agent Skill](https://img.shields.io/badge/Agent_Skill-SKILL.md_即装即用-3776AB.svg)](SKILL.md)

---

## ⚡ 0. 普通创作者最快上手（零显卡 / 免安装 / 浏览器真 AI 降噪 / 100% 本地离线）

👉 **直接打开免安装网页工作台（音频绝不上传服务器）**：**[https://yanspros.github.io/VoiceGraft/](https://yanspros.github.io/VoiceGraft/)**

解决 3 个**剪映根本做不到或做得很烂**的真实痛点：
1. **① 批量精修 · 砍呆滞停顿 · 拼整轨导 `.srt`**：一次性拖入 1~50 条配音，支持一键开启 **48kHz `DeepFilterNet3` AI 神经网络深度降噪**，自动砍掉句中呆滞长停顿（保留 `55ms` 字头 + `95ms` 字尾绝不吞字），完成棚录润色与音量拉平，一键导出 **48kHz 整轨成片 WAV + 精准句级 `.srt` 字幕**！
2. **② 克隆前 10 秒参考音体检仪 & AI 深度洗净黄金干声**：支持现场开麦录 10 秒或拖入录音，一秒抓出**微信转发压缩砍高频、空调风扇底噪、喷麦破音、卧室闷糊**，并自动调用本地 **48kHz `DeepFilterNet3` 神经网络模型**彻底抹平环境底噪（0 水流抽吸感），一键导出带首尾 `0.35s` 干净空白的 **48kHz 黄金参考干声 WAV**。
3. **③ 真人实测对比墙**：内置 4 组 100% 本人音色公平对比试听（4 招去塑料味 / 音色语气嫁接 4 种气场 / 卧室去闷糊 / 0.5x 慢放防吞字）。

> **开源致谢**：浏览器本地 AI 神经网络降噪模块基于 [Rikorose/DeepFilterNet](https://github.com/Rikorose/DeepFilterNet)（Apache-2.0 / MIT）的 48kHz WebAssembly 编译构建。

### 🤖 用 Claude Code / Codex / Antigravity？一句话安装 `SKILL.md`
把本仓库地址 `https://github.com/yanspros/VoiceGraft` 发给你的 AI 助手，直接说：**“帮我安装 VoiceGraft skill，帮我体检干声并批量精修这一批 AI 配音导成 SRT”**。

### 💻 命令行快速调用（纯 CPU 零显卡）

```bash
git clone https://github.com/yanspros/VoiceGraft.git
cd VoiceGraft
pip install -e .

# 1. 参考音 4 项声学体检 + 一键导出黄金参考干声（含首尾 0.35s 静音垫）
voicegraft check -i my_ref.wav --export-clean golden_ref_48k.wav

# 2. 单条 AI 长配音：棚录洗音 + 砍句中呆滞停顿（保留 55ms/95ms 防吞字）
voicegraft polish -i raw_narration.wav -o studio_out.wav --compress-pauses

# 3. 批量 2~50 条配音文件夹：统一洗音 + 砍停顿 + 拼成整轨 48kHz WAV + 生成精准 .srt
voicegraft batch -i ./clips_folder -o ./out_master --gap 0.18 --captions script_lines.txt
```

> **核心声学参数（Ep03 视频同款，可直接在剪映 / Audacity 手动抄作业）**：
> - **剪映 10 段均衡器（音频 → 均衡器）**：`31Hz / 62Hz` 拉 `-4 格` → `250Hz` 拉 `-3 格`（去卧室棉被闷糊）→ **`4kHz` 严禁上推**（红灯刺耳电音区）→ `8kHz` 抬 `+1.5 格`（补棚录空气感），其余 6 根归 0；手动切气口 30fps 留 **句头 2 帧 / 句尾 3 帧**（60fps 翻倍）。
> - **Audacity / AU / VoiceGraft 参数 EQ 对应值**：`85Hz` 高通切喷麦 → `130Hz +1.2dB` 暖胸腔 → `300Hz -3.0dB` 切卧室闷糊驻波 → `3.3kHz -0.8dB` 抑齿音 → `9.5kHz +1.5dB` 补空气感 → `-51 dBFS` 10ms RMS 保留 **55ms 字头声母垫 + 95ms 字尾韵母垫**。

---

## 1. 为什么常规 Zero-Shot TTS 配音总有一股“AI 味”？

在短视频、中长视频解说（B站 / 抖音 / YouTube）生产中，直接使用开源零样本语音克隆（Zero-Shot TTS）往往会踩中以下 **四大工程陷阱**：

| 常见翻车现象 | 底层声学/算法根因 | VoiceGraft 解决方案 |
| :--- | :--- | :--- |
| **1. 克隆自己声音“死气沉沉”** | 创作者在安静房间自录的 10 秒干声缺乏专业配音员的 **基频动态范围 ($F_0$ range)** 与重音停连，TTS 忠实复刻了这种平淡感 | **跨说话人韵律嫁接（Stage 2）**：保留 100% 本人音色，注入百万粉爆款解说的抑扬顿挫与气口节奏 |
| **2. 克隆爆款视频自带“金属电音/底噪”** | 原视频含立体声 BGM 与音效；传统相位抵消（Mid-Side $L-R$）无法分离双声道伴奏，残留伴奏造成 **声学提示污染 (Acoustic Prompt Contamination)** | **神经网络音源提纯（Stage 1）**：采用 Meta `htdemucs` 提取 100% 零伴奏录音室级纯干声，并在自然静音停顿处智能切片，杜绝句尾吞字粘连 |
| **3. 情绪表现力与多音字/数字准确率不可兼得** | `IndexTTS-2` 的 `emo_audio` 跨说话人韵律解耦极强，但缺乏阿拉伯数字正则化（如把 `2026` 读成 `二十二六`）；而 `Qwen3-TTS-1.7B` 多音字与数字满分，却无法单独解耦外部情绪参考 | **无陷阱锚点级联合成（Stage 2 $\rightarrow$ Stage 3）**：先用 `IndexTTS-2` 合成一句**不含任何数字与多音字陷阱**的 7 秒高能嫁接种子音频（`_cascade_ref.wav`），再喂给 `Qwen3-TTS-1.7B` 批量合成全片多音字/数字台词 |
| **4. 剪映/FFmpeg 切气口导致“吞声母/尾音爆音”** | 传统 `silenceremove=-42dB` 硬门限会削掉清辅音声母（如“不”的 `b`）和句尾轻声助词（如“了”） | **10ms 包络首尾保护垫（Stage 4）**：基于 `-51 dBFS` 能量包络定位首尾，强制保留 **首部 55ms 声母保护垫** 与 **尾部 95ms 韵母衰减垫** + 余弦淡入淡出 |

---

## 2. 系统架构（四阶段流水线）

```mermaid
flowchart LR
    subgraph S1["Stage 1: 神经网络音源提纯 (voicegraft.separator)"]
        V["爆款参考视频 / 音频\n(含 BGM 与游戏音效)"] -->|"Meta htdemucs\n四轨分离"| PV["100% 纯净人声干声\n(24kHz Mono + 85Hz~11kHz 滤波)"]
        V -->|"drums + bass + other"| PB["100% 无损立体声伴奏\n(44.1kHz Stereo BGM)"]
        PV -->|"slice_at_clean_pause\n40ms 最低能量窗搜索"| SL["零截断纯净参考切片\n(02_viral_clean_slice.wav)"]
    end

    subgraph S2["Stage 2: 跨说话人韵律嫁接 (voicegraft.graft)"]
        MY["创作者本人干声录音\n(spk_audio: 100% 本人音色)"] -->|"Mode B: 同频段韵律微嫁接"| IDX["IndexTTS-2 音色-情绪解耦\n(推荐 emo_alpha = 0.50~0.55, 避免跨频锁喉)"]
        SL -->|"emo_audio: ±3半音同频参考"| IDX
        IDX --> SEED["7s 高能嫁接种子音频\n(_cascade_ref.wav)"]
    end

    subgraph S3["Stage 3: 级联大模型零样本合成 (voicegraft.synthesizer)"]
        SEED -->|"Mode B 参考源"| QWEN["Qwen3-TTS-1.7B\n(多音字/数字大满贯 + 时长自愈重试)"]
        SL -->|"Mode C: 学术研究对照模式"| QWEN
        TXT["长篇解说分句脚本\n(JSON / 含年份、小数、多音字)"] --> QWEN
        QWEN --> RAW["24kHz 原始合成旁白队列"]
    end

    subgraph S4["Stage 4: 纯数学棚录洗音与包络保护 (voicegraft.mastering)"]
        RAW --> EQ["纯数学大振膜电容麦 EQ / 线性相位 FIR\n(85Hz高通 + 300Hz去闷-3dB + 3.3kHz抑齿音-0.8dB + 9.5kHz空气感)"]
        EQ --> ENV["10ms RMS 包络裁剪\n(首部 55ms 声母垫 + 尾部 95ms 韵母垫)"]
        ENV --> OUT["48kHz 成品级旁白 / 字幕对齐母带"]
        PB -.->|"可选: 动态包络闪避混音\n(mix_vocal_with_bgm)"| OUT
    end
```

---

## 3. 两种生产级工作流模式（Mode B vs Mode C）

在全片 31 句解说（约 5.5 分钟 1080p30 横评长视频）实测对比中，`VoiceGraft` 提供两种互补的高拟人方案：

| 模式 | 适用场景 | 音色归属 | 韵律与气口来源 | 实测表现（以 31 句横评长视频为例） |
| :--- | :--- | :--- | :--- | :--- |
| **Mode B (`prosody_graft`)**<br>本人音色嫁接爆款语气 | 个人 IP 账号、真人出镜/盲听揭晓、严禁使用他人音色的合规场景 | **100% 创作者本人音色** | 爆款视频解说员的抑扬顿挫、重音停连与紧凑语速 | 相比本人干声直出，全片自然语速紧凑 **14%**（从 `6分14秒` 浓缩至 `5分22秒`），彻底消除素人平淡感，且与本人真声盲听片段无缝衔接 |
| **Mode C (`direct_clone`)**<br>Demucs 纯净干声直克 | 1:1 爆款拆解复刻研究、特定风格化虚拟解说员 | **参考音频音色** | 参考音频原生气口与胸腔共鸣 | `htdemucs` 彻底剥离原片背景音乐与音效，合成人声零金属伪影；配合无损分离出的立体声 BGM 回填，可实现 1:1 影视级复刻 |

---

## 4. 快速开始 (Quickstart)

### 4.1 安装依赖

确保系统已安装 `ffmpeg`（并在 `PATH` 中），然后安装 `voicegraft`：

```bash
git clone https://github.com/yanspros/VoiceGraft.git
cd VoiceGraft
# 纯 CPU 洗音版（轻量，免装 PyTorch/Demucs）：
pip install -e .
# 如需完整 Stage 1-3（含 Demucs 音源分离）：
# pip install -e ".[full]"
```

### 4.2 进阶：配置 GPU 后端推理服务（仅 `run` 全链路需要，`polish` 无需配置！）

> ⚠️ **诚实说明**：`server/app_template.py` 仅为**进阶开发者自建 FastAPI 推理后端的接口契约参考模板（内部端点为 501 占位符）**，不包含大模型权重或一键推理实现。普通创作者请直接使用上方零显卡 `voicegraft polish`（或 `scripts/polish_wav.py`）处理你已导出的音频。

如需运行完整 `run` 流水线，请先在自有 GPU 机器上实现 `/indextts2/tts` 与 `/qwen3tts/tts` 接口，并配置环境变量：

```bash
export VOICEGRAFT_BASE_URL="http://127.0.0.1:8000"
export VOICEGRAFT_API_KEY="your_optional_bearer_token"
```

### 4.3 命令行一键运行 (CLI)

#### ① 仅运行 Stage 1：从媒体中无损分离纯人声与纯伴奏
```bash
voicegraft separate \
  --input path/to/sample.mp4 \
  --out-dir ./work/stems \
  --duration 15.0
```
输出：
- `01_demucs_pure_vocal.wav`（24kHz 单声道零伴奏纯人声，已过 85Hz–11kHz 滤波与峰值归一化）
- `01_demucs_pure_bgm.wav`（44.1kHz 双声道无损纯伴奏，完整保留底鼓、贝斯与立体声声场）

#### ② 运行方案 B（`prosody_graft`）：同频段情绪微嫁接到你本人的音色并批量合成剧本
```bash
voicegraft run \
  --mode prosody_graft \
  --viral-media path/to/pitch_matched_ref.mp4 \
  --my-voice path/to/my_dry_10s.wav \
  --script examples/sample_script.json \
  --out-dir ./outputs/mode_b \
  --emo-alpha 0.55 \
  --atempo 1.00
```

#### ③ 运行方案 C（`direct_clone` · 仅供声学学术评测对照，严禁未经授权商用）
```bash
voicegraft run \
  --mode direct_clone \
  --viral-media path/to/authorized_sample.mp4 \
  --viral-prompt "对应的精确参考文本" \
  --script examples/sample_script.json \
  --out-dir ./outputs/mode_c \
  --atempo 1.00
```

---

## 5. Python SDK 调用示例

```python
from voicegraft import VoiceGraftPipeline, GraftMode

pipe = VoiceGraftPipeline(
    base_url="http://127.0.0.1:8000",
    api_key="your_token",
)

# Stage 1 & 2: 提取纯人声 + 通过 IndexTTS-2 将爆款语气嫁接到本人音色，生成 7s 级联种子音频
ref_seed_wav, prompt_text = pipe.prepare_reference_seed(
    mode=GraftMode.PROSODY_GRAFT,
    viral_media_path="viral_benchmark.mp4",
    my_voice_wav="my_voice_10s.wav",
    work_dir="./work/seed_b",
    slice_start_s=0.54,
    slice_end_s=9.00,
    emo_alpha=0.55,
)

# Stage 3 & 4: 级联 Qwen3-TTS-1.7B 批量合成 + 广播级 EQ/压缩与 55ms/95ms 首尾保护垫
lines = [
    ("n01", "一段十秒的本人原声，八个开源语音模型同台竞技！"),
    ("n02", "我是做语音算法的，今天把八大开源TTS分成传统守门员和二〇二六新锐派两大阵营！"),
]
manifest = pipe.run_script_synthesis(
    lines=lines,
    ref_audio_path=ref_seed_wav,
    prompt_text=prompt_text,
    out_dir="./outputs/episode_01",
    atempo=1.02,
)
```

---

## 6. 目录结构

```text
VoiceGraft/
├── README.md                    # 项目文档、剪映参数对照与架构说明
├── LICENSE                      # Apache-2.0 开源协议
├── docs/
│   ├── index.html               # 真实人声对比墙 + 零安装纯本地浏览器洗音台（GitHub Pages）
│   └── demos/                   # 4 组 100% 本人音色实测 MP3（4 刀洗音 + Mode B 音色语气嫁接）
├── 一键洗音_拖入WAV即可.bat       # Windows 拖拽批处理（无 Python 自动唤起离线网页版）
├── scripts/
│   └── polish_wav.py            # 纯 CPU 零显卡单文件洗音脚本
├── pyproject.toml               # Python 包构建与 CLI 入口配置
├── requirements.txt             # 依赖列表
├── .env.example                 # 环境变量配置模板
├── voicegraft/                  # 核心算法与工程流水线包
│   ├── __init__.py
│   ├── separator.py           # Stage 1: Demucs (htdemucs) 音源分离与静音边界智能切片
│   ├── graft.py               # Stage 2: IndexTTS-2 跨说话人韵律嫁接（无数字陷阱锚点生成）
│   ├── synthesizer.py         # Stage 3: Qwen3-TTS-1.7B 级联批量合成与时长异常自愈
│   ├── mastering.py           # Stage 4: 广播级 EQ/压缩母带链 + 55ms/95ms 首尾保护垫 + 伴奏闪避混音
│   ├── pipeline.py            # 端到端双模式流水线编排 (Mode B & Mode C)
│   └── cli.py                 # 命令行工具入口 (`voicegraft`)
├── server/
│   └── app_template.py        # GPU 推理端 FastAPI 接口契约参考实现
└── examples/
    ├── demo_graft_my_voice.py # 示例 1：本人音色嫁接爆款语气（方案 B）
    ├── demo_direct_clone.py   # 示例 2：Demucs 纯干声直克（方案 C）
    ├── demo_1to1_replicate.py # 示例 3：含无损 BGM 回填的 1:1 原片复刻验证
    └── sample_script.json     # 示例分句台词脚本
```

---

## 7. 合规与伦理声明 (Ethics & Compliance)

1. **推荐优先使用 `Mode B (prosody_graft)`**：该模式仅迁移目标音频的宏观语速、基频起伏与停顿节奏，**最终合成语音的声纹音色 100% 属于创作者本人**，从根源上避免侵犯他人声音权与肖像/人格权。
2. **严禁未经授权商用克隆他人声纹**：`Mode C (direct_clone)` 及 `1:1 复刻脚本` 仅供声学算法研究与模型评测对比使用。请勿将未经授权的第三方人物声音用于商业发布、虚假冒充或误导性内容。
3. **主动添加 AI 合成标识**：公开发布由本工具生成的音视频内容时，请遵守《人工智能生成合成内容标识办法》及所在平台规范，主动勾选或注明“AI 生成/合成内容”标识。
4. **上游模型许可证约束**：本项目代码采用 `Apache-2.0` 协议开源；在使用上游模型权重时，请分别遵守 `Qwen3-TTS`（Apache-2.0）、`htdemucs`（MIT）及 `IndexTTS-2` 的各自许可证条款。
