@echo off
setlocal
echo ===============================================================================
echo     AUDIOBOOK STUDIO - DUNG VA GIAI PHONG PORT
echo ===============================================================================
echo.
echo Dang tat cac tien trinh tren Port 8000 va Port 3000...

for /f "tokens=5" %%a in ('netstat -aon ^| findstr :8000 ^| findstr LISTENING') do (
    echo [+] Dang tat tien trinh Backend PID %%a...
    taskkill /F /PID %%a >nul 2>&1
)

for /f "tokens=5" %%a in ('netstat -aon ^| findstr :3000 ^| findstr LISTENING') do (
    echo [+] Dang tat tien trinh Frontend PID %%a...
    taskkill /F /PID %%a >nul 2>&1
)

for /f "tokens=5" %%a in ('netstat -aon ^| findstr :3001 ^| findstr LISTENING') do (
    echo [+] Dang tat tien trinh Frontend PID %%a...
    taskkill /F /PID %%a >nul 2>&1
)

echo.
echo [OK] Da giai phong hoan toan Port 8000, Port 3000 va Port 3001.
ping 127.0.0.1 -n 2 > nul
