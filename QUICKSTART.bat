@echo off
REM ADNI NeuroClear Quick Start Guide for Windows

echo.
echo 🚀 ADNI NeuroClear - Frontend + Model Integration
echo ==================================================
echo.
echo ✅ Integration Complete!
echo.
echo 📋 QUICK START:
echo.
echo Option 1 - Automatic (Easiest):
echo    Run: .\start-app.ps1
echo.
echo Option 2 - Manual (Two Terminal Windows):
echo.
echo   Terminal 1 - Backend API:
echo   ─────────────────────────
echo   cd c:\Users\Asus\Downloads\ADNI_pre
echo   .\.venv\Scripts\Activate.ps1
echo   pip install -r api_requirements.txt
echo   python api_server.py
echo   ✓ API runs at http://localhost:5000
echo.
echo   Terminal 2 - Frontend:
echo   ─────────────────────
echo   cd c:\Users\Asus\Downloads\ADNI_pre\polished-create-main
echo   npm install
echo   npm run dev
echo   ✓ Frontend runs at http://localhost:5173
echo.
echo 🌐 OPEN BROWSER:
echo    http://localhost:5173
echo.
echo 📚 DOCUMENTATION:
echo    - INTEGRATION_GUIDE.md     ^(Full setup^)
echo    - INTEGRATION_COMPLETE.md  ^(What was changed^)
echo.
echo 🔑 KEY POINTS:
echo    - Backend: Flask API with model inference
echo    - Frontend: React with Vite
echo    - Original model files: UNCHANGED
echo    - GPU support: Auto-detected
echo.
echo ⚠️  REQUIREMENTS:
echo    - Python 3.8+ with venv
echo    - Node.js 16+ with npm
echo    - 100MB+ free disk space
echo.
echo 💡 FIRST TIME SETUP:
echo    1. Open Terminal 1 (Backend):
echo       cd c:\Users\Asus\Downloads\ADNI_pre
echo       .\.venv\Scripts\Activate.ps1
echo       pip install -r api_requirements.txt
echo       python api_server.py
echo.
echo    2. Open Terminal 2 (Frontend):
echo       cd c:\Users\Asus\Downloads\ADNI_pre\polished-create-main
echo       npm install
echo       npm run dev
echo.
echo    3. Open http://localhost:5173 in browser
echo.
echo 🎯 USAGE WORKFLOW:
echo    1. Upload MRI scan file
echo    2. Enter age (40-100) and gender
echo    3. Select XAI method (GradCAM/SHAP/LIME)
echo    4. View prediction and explanation
echo.
echo ✨ Ready to go!
echo.
pause
