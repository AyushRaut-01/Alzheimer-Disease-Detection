"""
Backend API server for ADNI model inference.
Integrates the FeatureConcatEnsemble model with the React frontend.
"""

import os
import time
import uuid
import torch
import json
from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
import numpy as np
import cv2
from PIL import Image
import io

from model.ensemble_model import FeatureConcatEnsemble
from explainability.grad_cam import GradCAM
from explainability.shap_explain import SHAPExplainer
from explainability.lime_explain import LIMEExplainer

app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm', 'nii', 'nii.gz'}
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Model configuration
NUM_CLASSES = 3
LABELS = ["CN", "MCI", "AD"]
IMG_SIZE = 224
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Global model and explainers
model = None
grad_cam = None
shap_explainer = None
lime_explainer = None


def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def load_model():
    """Load the ensemble model."""
    global model, grad_cam, shap_explainer, lime_explainer
    
    print("Loading model...")
    model = FeatureConcatEnsemble(num_classes=NUM_CLASSES, freeze_backbones=False)
    
    # Try to load pretrained weights
    model_path = 'outputs/best_model.pth'
    if os.path.exists(model_path):
        try:
            checkpoint = torch.load(model_path, map_location=DEVICE)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
            else:
                model.load_state_dict(checkpoint)
            print(f"✓ Loaded model from {model_path}")
        except Exception as e:
            print(f"⚠ Could not load weights from {model_path}: {e}")
    else:
        print(f"⚠ Model weights not found at {model_path}")
    
    model = model.to(DEVICE)
    model.eval()
    
    # Initialize explainers
    print("Initializing explainers...")
    try:
        grad_cam = GradCAM(model, DEVICE)
        print("✓ GradCAM initialized")
    except Exception as e:
        print(f"⚠ GradCAM initialization failed: {e}")
        grad_cam = None
    
    try:
        # Load SHAP background if available
        background_path = 'outputs/shap_background.pt'
        if os.path.exists(background_path):
            background = torch.load(background_path)
            # Check if background has correct number of channels
            if background.shape[1] != 3:
                print("⚠ Existing SHAP background has wrong channel count, recreating...")
                background = torch.randn(10, 3, IMG_SIZE, IMG_SIZE)
                torch.save(background, background_path)
        else:
            # Create a simple background if not available
            background = torch.randn(10, 3, IMG_SIZE, IMG_SIZE)
        
        shap_explainer = SHAPExplainer(model, DEVICE, background=background)
        print("✓ SHAP initialized")
    except Exception as e:
        print(f"⚠ SHAP initialization failed: {e}")
        shap_explainer = None
    
    try:
        lime_explainer = LIMEExplainer(model, DEVICE)
        print("✓ LIME initialized")
    except Exception as e:
        print(f"⚠ LIME initialization failed: {e}")
        lime_explainer = None
    
    print("✓ Model and explainers ready")


def preprocess_image(image_path):
    """
    Preprocess image to tensor.
    Handles various image formats.
    """
    try:
        img = Image.open(image_path).convert('RGB')
        img = img.resize((IMG_SIZE, IMG_SIZE))

        # Convert to tensor (C, H, W)
        img_array = np.array(img, dtype=np.float32) / 255.0
        img_array = np.transpose(img_array, (2, 0, 1))

        img_tensor = torch.from_numpy(img_array).unsqueeze(0).to(DEVICE)

        return img_tensor
    except Exception as e:
        raise ValueError(f"Failed to preprocess image: {str(e)}")


def run_inference(image_tensor, age, gender):
    """Run model inference."""
    start_time = time.time()
    
    with torch.no_grad():
        logits = model(image_tensor)
        probs = torch.softmax(logits, dim=1)
        prediction_idx = torch.argmax(probs, dim=1).item()
        probs_np = probs.cpu().numpy()[0]
    
    inference_time = time.time() - start_time
    
    return {
        'prediction': LABELS[prediction_idx],
        'prediction_idx': prediction_idx,
        'probabilities': {
            'cn': float(probs_np[0]),
            'mci': float(probs_np[1]),
            'ad': float(probs_np[2])
        },
        'inference_time': inference_time
    }


def load_rgb_image_np(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    return np.array(img, dtype=np.float32) / 255.0


def save_rgb_image_as_base64(image_path):
    img = Image.open(image_path).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE))
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    buffer.seek(0)
    import base64
    img_base64 = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{img_base64}"


def generate_xai_output(image_tensor, xai_method, original_image_path):
    """Generate XAI explanation and return the path to a saved fused image."""
    img_np = load_rgb_image_np(original_image_path)

    if img_np.ndim == 2:
        img_np = np.stack([img_np] * 3, axis=-1)
    img_np = img_np.astype(np.float32)
    if img_np.max() > 1.0:
        img_np = img_np / 255.0

    os.makedirs('outputs', exist_ok=True)
    save_path = os.path.join('outputs', f'xai_{uuid.uuid4().hex}.png')

    try:
        if xai_method == 'gradcam' and grad_cam is not None:
            cams = grad_cam.generate(image_tensor)
            _ = grad_cam.visualize(img_np, cams, save_path=save_path)
            return save_path

        if xai_method == 'shap' and shap_explainer is not None:
            # SHAPExplainer exposes `explain`, not `generate`.
            shap_values, class_idx = shap_explainer.explain(image_tensor)
            saved_paths = shap_explainer.visualize(img_np, shap_values, class_idx, save_path=save_path)
            # Return the primary jet image path for compatibility.
            return saved_paths.get('jet', save_path)

        if xai_method == 'lime' and lime_explainer is not None:
            # Use the model prediction class for the selected explanation label.
            with torch.no_grad():
                output = model(image_tensor)
                class_idx = int(torch.argmax(output, dim=1).item())

            explanation = lime_explainer.explain(img_np)
            _ = lime_explainer.visualize(img_np, explanation, class_idx, save_path=save_path)
            return save_path

        # Fallback: create a simple visualization
        print(f"⚠ {xai_method} explainer not available, generating placeholder")
        return generate_placeholder_heatmap(image_tensor)
    except Exception as e:
        print(f"XAI generation error: {e}")
        return generate_placeholder_heatmap(image_tensor)


def generate_placeholder_heatmap(image_tensor):
    """Generate a placeholder heatmap when explainer is unavailable."""
    img_np = image_tensor.cpu().detach().numpy()[0]
    if img_np.shape[0] == 1:
        img_np = np.repeat(img_np, 3, axis=0)
    img_rgb = np.transpose(img_np, (1, 2, 0))

    # Create a simple attention mask
    h, w = img_rgb.shape[:2]
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    mask = np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * (max(h, w) / 4) ** 2))

    heatmap = cv2.applyColorMap(np.uint8(mask * 255), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    blended = 0.45 * heatmap + 0.55 * img_rgb
    return np.clip(blended * 255, 0, 255).astype(np.uint8)


def save_image_as_base64(image_object):
    """Convert a numpy image, Matplotlib figure, or saved image path to base64 string."""
    try:
        if isinstance(image_object, str) and os.path.exists(image_object):
            with open(image_object, 'rb') as f:
                import base64
                img_base64 = base64.b64encode(f.read()).decode()
                return f"data:image/png;base64,{img_base64}"

        if hasattr(image_object, 'savefig'):
            buffer = io.BytesIO()
            facecolor = getattr(image_object, 'get_facecolor', lambda: 'white')()
            image_object.savefig(buffer, format='png', bbox_inches='tight', facecolor=facecolor)
            image_object.clf()
            buffer.seek(0)
            import base64
            img_base64 = base64.b64encode(buffer.getvalue()).decode()
            return f"data:image/png;base64,{img_base64}"

        image_array = image_object
        if image_array.max() <= 1.0:
            image_array = (image_array * 255).astype(np.uint8)
        else:
            image_array = image_array.astype(np.uint8)

        img = Image.fromarray(image_array)
        buffer = io.BytesIO()
        img.save(buffer, format='PNG')
        buffer.seek(0)

        import base64
        img_base64 = base64.b64encode(buffer.getvalue()).decode()
        return f"data:image/png;base64,{img_base64}"
    except Exception as e:
        print(f"Image encoding error: {e}")
        return None


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({
        'status': 'ok',
        'device': str(DEVICE),
        'model_loaded': model is not None
    })


@app.route('/predict', methods=['POST'])
def predict():
    """
    Main prediction endpoint.
    Expects: file, age, gender, xai_method
    """
    try:
        # Validate request
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400
        
        age = request.form.get('age', type=int)
        gender = request.form.get('gender', type=str)
        xai_method = request.form.get('xai_method', 'gradcam')
        
        if not age or age < 40 or age > 100:
            return jsonify({'error': 'Age must be between 40 and 100'}), 400
        
        if not gender or gender not in ['Male', 'Female']:
            return jsonify({'error': 'Invalid gender'}), 400
        
        if xai_method not in ['gradcam', 'shap', 'lime']:
            xai_method = 'gradcam'
        
        # Save uploaded file to a unique path to avoid collisions
        import uuid
        base_name = secure_filename(file.filename)
        unique_name = f"{uuid.uuid4().hex}_{base_name}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], unique_name)
        file.save(filepath)
        
        # Preprocess image
        image_tensor = preprocess_image(filepath)
        
        # Run inference
        inference_result = run_inference(image_tensor, age, gender)
        
        # Generate XAI output
        xai_heatmap = generate_xai_output(image_tensor, xai_method, filepath)
        xai_base64 = save_image_as_base64(xai_heatmap) if xai_heatmap is not None else None
        original_base64 = save_rgb_image_as_base64(filepath)

        # Prepare response
        response = {
            'success': True,
            'fileName': file.filename,
            'fileSize': os.path.getsize(filepath),
            'age': age,
            'gender': gender,
            'xai': xai_method,
            'completedAt': datetime.now().isoformat(),
            'inferenceSec': inference_result['inference_time'],
            'prediction': inference_result['prediction'],
            'predictionLabel': {
                'CN': 'Cognitively Normal',
                'MCI': 'Mild Cognitive Impairment',
                'AD': "Alzheimer's Disease"
            }[inference_result['prediction']],
            'confidence': max(inference_result['probabilities'].values()),
            'probs': inference_result['probabilities'],
            'originalImage': original_base64,
            'xaiImage': xai_base64
        }

        # Cleanup
        os.remove(filepath)
        
        return jsonify(response), 200
    
    except Exception as e:
        print(f"Prediction error: {e}")
        return jsonify({'error': str(e), 'success': False}), 500


@app.route('/model-info', methods=['GET'])
def model_info():
    """Get model information."""
    return jsonify({
        'model': 'FeatureConcatEnsemble',
        'architectures': ['ResNet50', 'EfficientNetB0', 'DenseNet121'],
        'num_classes': NUM_CLASSES,
        'labels': LABELS,
        'image_size': IMG_SIZE,
        'xai_methods': ['gradcam', 'shap', 'lime']
    })


if __name__ == '__main__':
    load_model()
    print("\n🚀 Starting API server on http://localhost:5000")
    print("Available endpoints:")
    print("  GET  /health          - Health check")
    print("  POST /predict         - Run inference")
    print("  GET  /model-info      - Model information")
    app.run(debug=False, host='0.0.0.0', port=5000)
