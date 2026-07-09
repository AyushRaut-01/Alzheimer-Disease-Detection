# NeuroClear Quick Start Script
# This script starts both the backend API server and frontend dev server

Write-Host ">>> NeuroClear Application Startup" -ForegroundColor Cyan
Write-Host "==================================`n" -ForegroundColor Cyan

# Get the project root directory
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

# Check if Python venv exists
if (-not (Test-Path "$projectRoot\.venv\Scripts\Activate.ps1")) {
    Write-Host "[WARNING] Virtual environment not found at .venv" -ForegroundColor Yellow
    Write-Host "Please create it first with: python -m venv .venv" -ForegroundColor Yellow
    exit 1
}

# Start API server in background
Write-Host "[INFO] Starting Backend API Server..." -ForegroundColor Green

$apiCommand = ". '$projectRoot\.venv\Scripts\Activate.ps1'; python '$projectRoot\api_server.py'"
$apiProcess = Start-Process powershell -ArgumentList "-NoExit -Command $apiCommand" -PassThru

Write-Host "[OK] API Server started (PID: $($apiProcess.Id))" -ForegroundColor Green

# Wait a bit for API to start
Start-Sleep -Seconds 3

# Start frontend dev server
Write-Host "`n[INFO] Starting Frontend Development Server..." -ForegroundColor Green

$frontendCommand = "cd '$projectRoot\polished-create-main'; npm run dev"
$frontendProcess = Start-Process powershell -ArgumentList "-NoExit -Command $frontendCommand" -PassThru

Write-Host "[OK] Frontend Server started (PID: $($frontendProcess.Id))" -ForegroundColor Green

Write-Host "`n[SUCCESS] Both servers are now running!`n" -ForegroundColor Cyan
Write-Host "[BROWSER] Open your browser and visit:" -ForegroundColor Cyan
Write-Host "   http://localhost:5173" -ForegroundColor Yellow
Write-Host "`n[API] Backend API:" -ForegroundColor Cyan
Write-Host "   http://localhost:5000" -ForegroundColor Yellow
Write-Host "`n[TIP] Press Ctrl+C in either terminal to stop that server" -ForegroundColor Cyan
Write-Host "[TIP] Close the terminal windows when done" -ForegroundColor Cyan
