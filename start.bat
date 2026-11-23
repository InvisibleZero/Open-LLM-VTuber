@echo off
setlocal
cd /d "%~dp0"

REM Local services (Ollama 11434 / VTuber 12393) must bypass the system proxy,
REM otherwise the OpenAI SDK gets a 502 from the proxy.
set "NO_PROXY=localhost,127.0.0.1,::1"
set "no_proxy=localhost,127.0.0.1,::1"

set "PATH=E:\_AI\z_Tools\FFmpeg;%PATH%"

uv run run_server.py

pause
