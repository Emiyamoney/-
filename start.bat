@echo off
chcp 65001 >nul
title Movie Recommendation System

echo ============================================
echo   Movie Recommendation System - Starting...
echo ============================================
echo.

:: Start Backend
echo [1/2] Starting Backend (FastAPI on port 8000)...
start "Backend" cmd /k "cd /d E:\modelling_and_evaluation && "C:\ProgramData\miniconda3\python.exe" -m uvicorn backend.app:app --reload --port 8000"

:: Wait for backend
timeout /t 4 /nobreak >nul

:: Start Frontend
echo [2/2] Starting Frontend (Next.js on port 3000)...
start "Frontend" cmd /k "cd /d E:\modelling_and_evaluation\frontend && "C:\Program Files\nodejs\node.exe" "C:\Program Files\nodejs\node_modules\npm\bin\npm-cli.js" run dev"

:: Open browser
timeout /t 5 /nobreak >nul
start http://localhost:3000

echo.
echo ============================================
echo   Backend:  http://localhost:8000
echo   Frontend: http://localhost:3000
echo ============================================
echo.
echo Press any key to close this window (servers keep running)...
pause >nul
