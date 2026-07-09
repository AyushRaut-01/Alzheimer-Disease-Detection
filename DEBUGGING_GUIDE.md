# ADNI Neuroclear - Quick Debugging Reference

## 🚨 Common Issues & Solutions

### Backend Won't Start
```
ERROR: ModuleNotFoundError: No module named 'flask'
```
**Solution:**
```bash
pip install -r api_requirements.txt
```

---

### "Cannot reach the backend server"
**Root causes:**
1. Backend not running
2. Wrong port
3. CORS issue
4. Firewall blocking

**Debug:**
```bash
# Terminal 1: Check if port 5000 is open
netstat -an | findstr :5000

# Terminal 2: Start backend
python api_server.py

# Should output: "Running on http://127.0.0.1:5000"
```

---

### Model weights won't load
```
⚠ Could not load weights from outputs/best_model.pth
```
**Solution:**
```bash
# Check file exists
ls outputs/best_model.pth

# Verify format
python -c "import torch; c=torch.load('outputs/best_model.pth'); print(c.keys())"

# If no 'model_state_dict', checkpoint needs fixing
```

---

### Grad-CAM returns black/empty image
**Debug steps:**
```python
# Add to grad_cam.py generate() method:
print(f"Gradients: min={grads.min()}, max={grads.max()}")
print(f"Activations: min={acts.min()}, max={acts.max()}")
print(f"CAM: min={cam.min()}, max={cam.max()}")

# Black output = CAM values all same
# Check layer hooks are registered correctly
```

---

### SHAP background missing
```
⚠ SHAP initialization failed: [error message]
```
**Solution:**
```bash
# Create background file
python -c "
import torch
from model.ensemble_model import FeatureConcatEnsemble
import os

os.makedirs('outputs', exist_ok=True)
background = torch.randn(10, 3, 224, 224)
torch.save(background, 'outputs/shap_background.pt')
print('Background saved')
"
```

---

### Image upload fails
```
File type not allowed
```
**Check:**
```python
# In api_server.py line ~28
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm', 'nii', 'nii.gz'}

# Add more types if needed
```

---

### API returns 500 error
**Steps:**
1. Check backend console for error message
2. Look for "Prediction error:" line
3. Test endpoint via curl:
```bash
curl -X POST \
  -F "file=@test.png" \
  -F "age=65" \
  -F "gender=Male" \
  -F "xai_method=gradcam" \
  http://localhost:5000/predict | python -m json.tool
```

---

### Frontend shows blank result page
**Causes:**
1. xaiImage encoding failed
2. originalImage encoding failed
3. Backend didn't return images

**Debug:**
```javascript
// In browser console
const result = JSON.parse(sessionStorage.getItem('neuroclear_result'));
console.log('Original image length:', result.originalImage.length);
console.log('XAI image length:', result.xaiImage.length);
console.log('Prediction:', result.prediction);
```

---

## 🔧 File Modification Checklist

| Issue | File | Line | Change |
|-------|------|------|--------|
| Port 5000 already in use | `api_server.py` | 394 | Change port number |
| CORS errors | `api_server.py` | 27 | Adjust CORS settings |
| GPU memory errors | `api_server.py` | 43 | Force CPU: `device="cpu"` |
| Slow inference | `api_server.py` | 77 | Lower num_samples in SHAP |
| XAI not showing | `explainability/` | Various | Check explainer initialization |
| Model overfitting | `train.py` | 75-80 | Increase dropout or reduce epochs |

---

## 📊 Quick Verification Checklist

- [ ] Backend running: `python api_server.py`
- [ ] Model loaded: See "✓ Model and explainers ready" in logs
- [ ] Frontend connected: Try /upload page
- [ ] API responding: `curl http://localhost:5000/health`
- [ ] Test prediction: Upload image and check result
- [ ] All XAI methods: Test gradcam, shap, lime

---

## 🎯 Testing Commands

**Health check:**
```bash
curl http://localhost:5000/health | python -m json.tool
```

**Model info:**
```bash
curl http://localhost:5000/model-info | python -m json.tool
```

**Full prediction:**
```bash
curl -X POST \
  -F "file=@test_image.png" \
  -F "age=65" \
  -F "gender=Male" \
  -F "xai_method=gradcam" \
  http://localhost:5000/predict | python -m json.tool
```

---

## 📁 Critical Files During Debugging

**Backend Issues:** Start here in order
1. `api_server.py` - Main entry point
2. `model/ensemble_model.py` - Model architecture
3. `explainability/*` - XAI methods
4. `dataset/loader.py` - Data loading

**Frontend Issues:** Start here in order
1. `polished-create-main/src/routes/analyzing.tsx` - API call
2. `polished-create-main/src/routes/result.tsx` - Result display
3. `polished-create-main/src/lib/uploadState.ts` - State management

**Data Issues:** Start here in order
1. `processed_data/metadata/final_metadata.csv` - Labels
2. `processed_data/slices/` - Check if images exist
3. `raw_data/` - Check raw MRI files

---

## 🔍 Viewing Logs

**Backend logs:**
```
# Printed to console when starting api_server.py
# Look for: ✓ or ⚠ messages
```

**Browser console:**
```
Open DevTools (F12) → Console tab
Look for fetch errors, JSON parse errors
```

**Network tab:**
```
F12 → Network tab
Click POST /predict request
Check response status and body
```

---

## 🆘 When All Else Fails

```bash
# 1. Kill all Python processes
# 2. Kill all node processes
# 3. Clear uploads folder
rm -rf uploads/*
# 4. Clear sessionStorage
# F12 → Application → Session Storage → Clear All
# 5. Restart everything from scratch
python api_server.py
# Then reload frontend
```

---

## 📞 Where to Look for Each Error Type

| Error Message | File | Function |
|---|---|---|
| `ModuleNotFoundError: flask` | api_server.py | Line 11 |
| `Model won't load` | api_server.py | `load_model()` |
| `No file provided` | api_server.py | `predict()` - Line 320 |
| `File type not allowed` | api_server.py | `allowed_file()` |
| `Age must be between 40 and 100` | api_server.py | `predict()` - Line 326 |
| `GradCAM initialization failed` | api_server.py | `load_model()` - Line 86 |
| `SHAP initialization failed` | api_server.py | `load_model()` - Line 102 |
| `Cannot reach backend` | analyzing.tsx | Line 55 |
| `Blank XAI image` | api_server.py | `save_image_as_base64()` |

---

**Last updated:** May 16, 2026

