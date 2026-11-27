@echo off
chcp 65001 >nul
title VoiceGraft 零显卡 3 秒棚录洗音（拖入音频即可）
if "%~1"=="" (
    echo ==============================================================
    echo   VoiceGraft 纯CPU 3秒棚录洗音工具（零显卡 / 免费开源）
    echo ==============================================================
    echo   用法 1（免 Python 推荐）：正在自动打开浏览器离线洗音台...
    echo   用法 2（命令行批处理）  ：把任意 .wav/.mp3/.m4a 拖到本图标上松手，
    echo                            3秒内自动在同目录生成 *_studio.wav！
    echo ==============================================================
    if exist "%~dp0docs\index.html" start "" "%~dp0docs\index.html"
    pause
    exit /b 0
)
set "INPUT=%~1"
set "OUTPUT=%~dpn1_studio.wav"
where python >nul 2>nul
if errorlevel 1 (
    echo [提示] 检测到本机未安装 Python，正在为你自动打开免安装离线网页版洗音台...
    if exist "%~dp0docs\index.html" start "" "%~dp0docs\index.html"
    pause
    exit /b 0
)
echo [VoiceGraft] 正在 3 秒棚录洗音（去卧室棉被闷糊 + 补空气感 + 留 55ms/95ms 防吞字）...
python "%~dp0scripts\polish_wav.py" -i "%INPUT%" -o "%OUTPUT%"
if errorlevel 1 (
    echo [提示] Python 依赖未补齐，正在为你打开零安装离线网页版洗音台（拖入即用）...
    if exist "%~dp0docs\index.html" start "" "%~dp0docs\index.html"
    pause
    exit /b 1
)
echo [完成] 已输出 48kHz 棚录质感音频：%OUTPUT%
pause
