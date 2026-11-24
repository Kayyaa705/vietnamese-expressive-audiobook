@echo off
setlocal enabledelayedexpansion
title VieNeu-TTS Audiobook Studio - Docker Launcher
cd /d "%~dp0"

echo ==============================================================================
echo    VIENEU-TTS AUDIOBOOK STUDIO - DOCKER LAUNCHER
echo ==============================================================================
echo.

:: 1. Kiem tra Docker Daemon
docker info >nul 2>&1
if %errorlevel% neq 0 (
    echo [LOI] Docker Desktop chua duoc khoi dong hoac chua bat WSL2.
    echo Vui long mo Docker Desktop truoc khi chay script nay!
    pause
    exit /b 1
)
echo [OK] Docker Desktop dang hoat dong san sang.

:: 2. Kiem tra GPU ho tro NVIDIA Container Toolkit
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi >nul 2>&1
if %errorlevel% equ 0 (
    echo [OK] NVIDIA GPU Container Runtime da duoc kich hoat thanh cong.
) else (
    echo [CANH BAO] NVIDIA Container Toolkit chua san sang; he thong co the chay CPU fallback.
)

:: 3. Khoi dong toan bo cac Container bang Docker Compose
echo.
echo [*] Dang khoi dong cac Container (Backend FastAPI :8000 + Frontend Vite :3000)...
docker compose up -d

if %errorlevel% neq 0 (
    echo [LOI] Khoi dong Docker Compose that bai. Vui long kiem tra file log.
    pause
    exit /b 1
)

echo.
echo ==============================================================================
echo  [HOAN TAT] He thong Audiobook Studio da san sang:
echo   - Giao dien Web Studio : http://localhost:3000
echo   - API Backend FastAPI  : http://localhost:8000
echo   - Swagger API Docs     : http://localhost:8000/docs
echo ==============================================================================
echo.
echo Nhan phim bat ky de mo trinh duyet...
pause >nul
start http://localhost:3000
