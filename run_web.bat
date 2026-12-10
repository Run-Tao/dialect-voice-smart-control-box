@echo off
cd /d %~dp0
set HTTP_PROXY=
set HTTPS_PROXY=
set ALL_PROXY=
set NO_PROXY=*
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8
set KMP_DUPLICATE_LIB_OK=TRUE
echo ======================================================
echo   方言智居 DialectHome · 现场展示一键启动
echo   服务就绪后将自动打开 http://127.0.0.1:8000/
echo ======================================================
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "for ($i=0; $i -lt 45; $i++) { try { $r = Invoke-WebRequest -UseBasicParsing -Uri 'http://127.0.0.1:8000/healthz' -TimeoutSec 2; if ($r.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:8000/'; break } } catch {}; Start-Sleep -Milliseconds 700 }"
.venv\Scripts\python.exe src\dialect_home\server.py
pause
