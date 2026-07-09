# Integration Guide: Frontend + Model API

This document explains how to run the ADNI NeuroClear application with the frontend integrated with the ML model backend.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────┐
│                  React Frontend (Vite)                      │
│            (polished-create-main, TanStack Start)           │
│                   http://localhost:5173                     │
└────────────────────────┬────────────────────────────────────┘
                         │ API Calls (FormData)
                         │ POST /predict
                         ▼
┌─────────────────────────────────────────────────────────────┐
│              Flask Backend API Server                        │
│                   http://localhost:5000                     │
│                                                              │
│  - Load ensemble model (ResNet50+EfficientNet+DenseNet)    │
│  - Run inference on MRI scans                               │
│  - Generate XAI explanations (GradCAM, SHAP, LIME)          │
│  - Return results as JSON                                   │
└─────────────────────────────────────────────────────────────┘
```

## Setup Instructions

### 1. Backend (Python API Server)

#### Install dependencies:
```bash
pip install -r api_requirements.txt
```

The API requires:
- `flask` - Web framework
- `flask-cors` - Handle CORS requests from frontend
- `torch` - PyTorch for model inference
- `torchvision` - Vision models
- `pillow` - Image processing
- `numpy` - Numerical operations

#### Run the API server:
```bash
python api_server.py
```

The server will start at `http://localhost:5000` and automatically:
- Load the trained ensemble model from `outputs/best_model.pth`
- Initialize explainability modules (GradCAM, SHAP, LIME)
- Listen for prediction requests

**API Endpoints:**
- `GET /health` - Health check
- `POST /predict` - Run inference on uploaded MRI scan
- `GET /model-info` - Get model architecture info

#### Example API request (curl):
```bash
curl -X POST http://localhost:5000/predict \
  -F "file=@mri_scan.png" \
  -F "age=65" \
  -F "gender=Male" \
  -F "xai_method=gradcam"
```

### 2. Frontend (React Application)

#### Install dependencies:
```bash
cd polished-create-main
npm install
```

#### Configure API URL:
Create a `.env.local` file in the `polished-create-main` directory:
```
VITE_API_URL=http://localhost:5000
```

Alternatively, the frontend defaults to `http://localhost:5000` if not specified.

#### Run development server:
```bash
npm run dev
```

The frontend will be available at `http://localhost:5173`

#### Build for production:
```bash
npm run build
```

### 3. Running Both Together

**Terminal 1 - Backend:**
```bash
cd c:\Users\Asus\Downloads\ADNI_pre
python api_server.py
```

**Terminal 2 - Frontend:**
```bash
cd c:\Users\Asus\Downloads\ADNI_pre\polished-create-main
npm run dev
```

Then open `http://localhost:5173` in your browser.

## Workflow

1. **Upload Page** (`/upload`)
   - User uploads MRI scan file (PNG, JPG, DCM, NII)
   - Enter patient age (40-100)
   - Select gender (Male/Female)
   - Choose XAI method (GradCAM, SHAP, or LIME)

2. **Analyzing Page** (`/analyzing`)
   - File is read and stored in sessionStorage
   - Progress bar shows processing stages
   - Sends request to backend API `/predict` endpoint
   - Receives predictions and XAI heatmap

3. **Result Page** (`/result`)
   - Displays classification (CN/MCI/AD)
   - Shows probability distribution
   - Displays XAI heatmap highlighting important regions
   - Shows inference time and model details

## Model Architecture

**FeatureConcatEnsemble**
- ResNet50 (ImageNet pretrained)
- EfficientNetB0 (ImageNet pretrained)
- DenseNet121 (ImageNet pretrained)
- Feature concatenation → Dense fusion head
- Output: 3-class softmax (CN, MCI, AD)

Model weights: `outputs/best_model.pth`

## Explainability Methods

- **GradCAM** - Gradient-weighted Class Activation Maps
- **SHAP** - SHapley Additive exPlanations  
- **LIME** - Local Interpretable Model-agnostic Explanations

All methods generate heatmaps showing which MRI regions drove the prediction.

## Troubleshooting

### API Connection Error
If the frontend shows "API request failed":
1. Verify backend is running: `http://localhost:5000/health`
2. Check `VITE_API_URL` is correct in `.env.local`
3. Ensure CORS is enabled (flask-cors is installed)
4. Check browser console for detailed error message

### Model Loading Error
If API shows "Could not load weights":
1. Ensure `outputs/best_model.pth` exists
2. Check file is not corrupted
3. Verify PyTorch and compatible CUDA versions
4. API will continue with uninitialized weights as fallback

### File Upload Issues
- Maximum file size: 100MB
- Supported formats: PNG, JPG, JPEG, DCM, NII, NII.GZ
- File must be grayscale or will be converted

### VITE_API_URL Not Working
The frontend looks for API at:
1. `import.meta.env.VITE_API_URL` (from .env.local)
2. Falls back to `http://localhost:5000` if not set

## Performance Notes

- **Inference time**: 2-6 seconds (depending on GPU)
- **XAI generation**: 1-3 seconds (varies by method)
- **GPU recommended**: Significantly faster on NVIDIA GPU with CUDA
- **CPU mode**: Works but slower (5-10x slower)

To verify GPU usage:
```python
import torch
print(torch.cuda.is_available())  # Should be True if GPU available
```

## File Structure

```
c:\Users\Asus\Downloads\ADNI_pre\
├── api_server.py                 # Flask backend API
├── api_requirements.txt           # Backend dependencies
├── requirements.txt               # Original Python deps
├── model/
│   └── ensemble_model.py         # Model definition
├── explainability/
│   ├── grad_cam.py              # GradCAM implementation
│   ├── shap_explain.py          # SHAP implementation
│   └── lime_explain.py          # LIME implementation
├── outputs/
│   ├── best_model.pth           # Trained model weights
│   └── ...
├── polished-create-main/         # React frontend
│   ├── package.json
│   ├── .env.local               # (Create this) API URL config
│   ├── src/
│   │   └── routes/
│   │       ├── upload.tsx       # Upload page
│   │       ├── analyzing.tsx    # Processing page
│   │       └── result.tsx       # Results page
│   └── ...
└── ...
```

## Development Notes

### Adding New XAI Methods
1. Create new explainer in `explainability/` (e.g., `integrated_gradients.py`)
2. Add import in `api_server.py`
3. Add condition in `generate_xai_output()` function
4. Update frontend XAI dropdown options

### Extending API
- Add new endpoints in `api_server.py`
- Use `@app.route()` decorator
- Return JSON responses
- Frontend can call via `fetch()`

### Improving Model Performance
- Fine-tune on more ADNI data in `train.py`
- Adjust ensemble weights
- Try different backbone architectures
- Increase batch size for training

## Support

For issues with:
- **Model training**: Check `train.py` and `config.py`
- **Data processing**: Check `run_pipeline.py` and `src/`
- **Explainability**: Check individual modules in `explainability/`
- **Frontend**: Check React components in `polished-create-main/src/`
