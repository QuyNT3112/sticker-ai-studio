@echo off
cd /d "%~dp0"
set HF_HOME=D:\Model LLM\hf_cache
set TORCH_HOME=D:\Model LLM\torch_cache
set U2NET_HOME=D:\Model LLM\u2net_cache
echo Starting AI Sticker Studio on http://127.0.0.1:8000 ...
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
pause
