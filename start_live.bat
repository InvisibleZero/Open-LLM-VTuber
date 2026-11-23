@echo off
setlocal
cd /d "%~dp0"

REM Local services (Ollama 11434 / VTuber 12393 / IndexTTS 9880) must bypass
REM the system proxy, otherwise the OpenAI SDK gets a 502 from the proxy.
set "NO_PROXY=localhost,127.0.0.1,::1"
set "no_proxy=localhost,127.0.0.1,::1"
set "PATH=E:\_AI\z_Tools\FFmpeg;%PATH%"

REM [0/3] IndexTTS-2 must be listening before the server starts talking.
netstat -ano | findstr ":9880" | findstr "LISTENING" >nul
if errorlevel 1 (
  echo [0/3] Starting IndexTTS-2 service on port 9880 ...
  start "IndexTTS-2" cmd /k "cd /d E:\_AI\Projects\TTS\index-tts && .venv\Scripts\python.exe tts_server.py --port 9880"
  echo Waiting for the model to load, about 20s ...
  timeout /t 20 /nobreak >nul
) else (
  echo [0/3] IndexTTS-2 already listening on 9880.
)

echo [1/3] Starting VTuber server ...
start "VTuber Server" cmd /k "cd /d "%~dp0" && set "NO_PROXY=localhost,127.0.0.1,::1" && set "no_proxy=localhost,127.0.0.1,::1" && set "PATH=E:\_AI\z_Tools\FFmpeg;%PATH%" && uv run run_server.py"

echo Waiting for server to be ready (about 20s) ...
timeout /t 20 /nobreak >nul

echo [2/3] Starting Bilibili danmaku bridge ...
uv run python scripts\live_bridge.py

pause
