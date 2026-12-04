@echo off
cd /d %~dp0
set PYTHONUTF8=1
start "M5StickS3 Cloud Engine" /min cmd /c "D:\Projects\esp32-dialect-voice\backend\run_cloud.bat"
.venv\Scripts\python.exe src\dialect_home\server.py
pause