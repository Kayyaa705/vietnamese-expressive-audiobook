@echo off
chcp 65001 > nul
echo ================================================================================
echo    VIETNAMESE EXPRESSIVE AUDIOBOOK STUDIO - LOCAL SERVER
echo ================================================================================
echo Đang kích hoạt môi trường...
set "PATH=C:\Users\TAN DUC\anaconda3;C:\Users\TAN DUC\anaconda3\Scripts;C:\Users\TAN DUC\anaconda3\Library\bin;%PATH%"

cd /d "%~dp0backend"
echo Đang khởi động Backend Server tại http://localhost:8000 ...
start "Audiobook Studio Server" "C:\Users\TAN DUC\anaconda3\python.exe" -m uvicorn app:app --host 0.0.0.0 --port 8000 --reload

timeout /t 3 > nul
echo Đang mở trình duyệt giao diện Studio...
start http://localhost:8000

echo ================================================================================
echo Hệ thống đang chạy tại http://localhost:8000
echo Nhấn Ctrl+C trong cửa sổ server để dừng.
echo ================================================================================
pause
