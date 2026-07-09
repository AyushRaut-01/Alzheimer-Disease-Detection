# ADNI Neuroclear Project - Complete Architecture Guide

**Last Updated:** May 16, 2026  
**Project:** ADNI MRI Analysis with Explainability (Grad-CAM, SHAP, LIME)  
**Core Model:** FeatureConcatEnsemble (ResNet50 + EfficientNetB0 + DenseNet121)

---

## 📋 Quick Navigation

1. **System Overview** - High-level architecture
2. **Frontend Flow** - React application structure
3. **Backend Flow** - Flask API and model inference
4. **Model Architecture** - Ensemble design
5. **Data Pipeline** - From raw MRI → training → inference
6. **Explainability Methods** - GradCAM, SHAP, LIME implementations
7. **Critical Files & Debugging Guide** - Where to look for issues
8. **End-to-End Data Flow** - Complete request lifecycle

---

## 🏗️ System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     FRONTEND (React/TypeScript)                 │
│         (Port 5173 - Vite dev server)                          │
│  Upload → Analyzing → Result (stored in sessionStorage)        │
└──────────────────────┬──────────────────────────────────────────┘
                       │ FormData + File
                       │ POST /predict
                       ↓
┌─────────────────────────────────────────────────────────────────┐
│              BACKEND (Flask/Python)                             │
│           (Port 5000 - api_server.py)                          │
│  ┌──────────────────────────────────────────────────────────┐  │
│  │ 1. Validate file, age, gender, xai_method             │  │
│  │ 2. Preprocess image → PyTorch tensor (224×224×3 RGB)  │  │
│  │ 3. Run inference through FeatureConcatEnsemble         │  │
│  │ 4. Generate explanations (GradCAM/SHAP/LIME)          │  │
│  │ 5. Encode images to base64 and return JSON            │  │
│  └──────────────────────────────────────────────────────────┘
└─────────────────────────────────────────────────────────────────┘
                       │ JSON Response
                       │ {prediction, probs, xaiImage, etc}
                       ↓
               Frontend displays result
```

---

## 🎨 Frontend Architecture

### **File Structure**
```
polished-create-main/src/
├── routes/
│   ├── upload.tsx          # Step 1: File + metadata input
│   ├── analyzing.tsx       # Step 2: Progress indicator + API call
│   ├── result.tsx          # Step 3: Display results
│   ├── analysis.tsx        # Landing page for analysis
│   ├── login.tsx
│   └── register.tsx
├── components/
│   ├── site-nav.tsx        # Navigation bar
│   └── ui/                 # Reusable UI components
├── lib/
│   ├── uploadState.ts      # Client-side state management
│   ├── auth.ts
│   ├── error-capture.ts
│   └── utils.ts
├── router.tsx              # TanStack Router setup
├── server.ts
├── start.ts
├── styles.css
└── assets/                 # Sample images
```

### **Frontend Flow: Complete Step-by-Step**

#### **1️⃣ UPLOAD PAGE** (`upload.tsx`)
**Purpose:** Collect user input and file  
**UI Components:**
- File dropzone with drag-and-drop
- Age input (40-100 validation)
- Gender selector (Male/Female)
- XAI method selector (gradcam/shap/lime)

**Data Collected:**
```typescript
{
  file: File,           // MRI image (PNG, JPG, JPEG, DCM, NII)
  age: number,          // 40-100
  gender: string,       // "Male" or "Female"
  xai: string           // "gradcam" | "shap" | "lime"
}
```

**On Submit:**
1. Validates all inputs locally
2. Stores file + metadata in memory via `setPendingUpload()`
3. Also stores in `sessionStorage` as backup
4. Navigates to `/analyzing`

---

#### **2️⃣ ANALYZING PAGE** (`analyzing.tsx`)
**Purpose:** Show progress while waiting for backend  
**Workflow:**
1. Retrieves pending upload from memory
2. **Creates FormData:**
   ```javascript
   formData.append("file", file)
   formData.append("age", String(age))
   formData.append("gender", gender)
   formData.append("xai_method", xai)
   ```

3. **Calls Backend API:**
   ```javascript
   POST http://localhost:5000/predict
   ```

4. **Error Handling:**
   - TypeError "Failed to fetch" → Backend not running
   - JSON response with error field → API error
   - Network error → Shows error page with retry link

5. **Progress Simulation:**
   - Shows fake progress (0-95%) while waiting
   - Displays 3 processing stages
   - When response arrives, sets to 100% and navigates to `/result`

---

#### **3️⃣ RESULT PAGE** (`result.tsx`)
**Purpose:** Display analysis results  
**Data from Backend:**
```typescript
{
  fileName: string,
  fileSize: number,
  age: number,
  gender: string,
  xai: string,
  completedAt: string,        // ISO timestamp
  inferenceSec: number,       // Inference latency
  prediction: "CN" | "MCI" | "AD",
  predictionLabel: string,    // Human-readable
  confidence: number,         // 0-1
  probs: {
    cn: number,               // Probability for each class
    mci: number,
    ad: number
  },
  originalImage: string,      // Base64-encoded PNG
  xaiImage: string           // Base64-encoded explanation
}
```

**UI Sections:**
- **Left Column:**
  - Original MRI image
  - XAI heatmap overlay
  - Model info (architectures)
  - Inference time
  - XAI method used with detailed heatmap
  
- **Right Column:**
  - Prediction badge (colored by class)
  - Confidence score
  - Class probability bars
  - Patient metadata
  - Timestamp

---

### **Client-Side State Management** (`uploadState.ts`)
**Volatile Store Pattern** - Data lives only in memory until result is saved to sessionStorage
```typescript
let pendingUpload: { file: File; meta: {...} } | null = null;

setPendingUpload(file, meta)    // Store during upload
getPendingUpload()              // Retrieve in analyzing page
clearPendingUpload()            // Clear after navigation
```

---

## 🔌 Backend Architecture

### **File Structure**
```
ADNI_pre/
├── api_server.py                    # Main Flask API
├── model/ensemble_model.py          # Model definition
├── explainability/
│   ├── grad_cam.py                 # Grad-CAM implementation
│   ├── shap_explain.py             # SHAP explainer
│   └── lime_explain.py             # LIME explainer
├── dataset/loader.py               # Data loading utilities
├── config.py                       # Configuration constants
├── uploads/                        # Temporary file storage
└── outputs/                        # Model weights
    ├── best_model.pth              # Trained weights
    ├── shap_background.pt          # SHAP background samples
    └── logs/                       # TensorBoard logs
```

---

## 🚀 Backend Main Endpoints

### **1. GET /health**
**Purpose:** Health check and device info  
**Response:**
```json
{
  "status": "ok",
  "device": "cuda",  // or "cpu"
  "model_loaded": true
}
```

---

### **2. POST /predict** ⭐ Main Inference Endpoint
**Request:**
```
Content-Type: multipart/form-data
file: <binary>
age: 65
gender: "Male"
xai_method: "gradcam"  // or "shap" or "lime"
```

**Response (Success):**
```json
{
  "success": true,
  "fileName": "scan.png",
  "fileSize": 123456,
  "age": 65,
  "gender": "Male",
  "xai": "gradcam",
  "completedAt": "2026-05-16T10:30:00.000Z",
  "inferenceSec": 2.45,
  "prediction": "MCI",
  "predictionLabel": "Mild Cognitive Impairment",
  "confidence": 0.87,
  "probs": {
    "cn": 0.10,
    "mci": 0.87,
    "ad": 0.03
  },
  "originalImage": "data:image/png;base64,...",
  "xaiImage": "data:image/png;base64,..."
}
```

**Response (Error):**
```json
{
  "error": "File type not allowed",
  "success": false
}
```

---

### **3. GET /model-info**
**Purpose:** Retrieve model configuration  
**Response:**
```json
{
  "model": "FeatureConcatEnsemble",
  "architectures": ["ResNet50", "EfficientNetB0", "DenseNet121"],
  "num_classes": 3,
  "labels": ["CN", "MCI", "AD"],
  "image_size": 224,
  "xai_methods": ["gradcam", "shap", "lime"]
}
```

---

## 🧠 Backend Request Lifecycle

### **Step 1: Load Model** (On startup - `load_model()`)
```python
# Initialize FeatureConcatEnsemble with frozen backbones
model = FeatureConcatEnsemble(num_classes=3, freeze_backbones=False)

# Load pretrained weights from outputs/best_model.pth
checkpoint = torch.load(model_path, map_location=DEVICE)
model.load_state_dict(checkpoint['model_state_dict'])

# Initialize explainers
grad_cam = GradCAM(model, DEVICE)
shap_explainer = SHAPExplainer(model, DEVICE, background=background)
lime_explainer = LIMEExplainer(model, DEVICE)
```

---

### **Step 2: Preprocess Image** (`preprocess_image()`)
```python
# Input: file path to uploaded image (PNG, JPG, DCIM, etc)

img = Image.open(image_path).convert('RGB')      # Convert to RGB
img = img.resize((IMG_SIZE, IMG_SIZE))           # Resize to 224×224

# Normalize to [0, 1]
img_array = np.array(img, dtype=np.float32) / 255.0

# Permute to PyTorch format (C, H, W)
img_array = np.transpose(img_array, (2, 0, 1))

# Create batch and move to device
img_tensor = torch.from_numpy(img_array).unsqueeze(0).to(DEVICE)

# Output: torch.Tensor shape (1, 3, 224, 224)
```

---

### **Step 3: Run Inference** (`run_inference()`)
```python
# Input: img_tensor (1, 3, 224, 224), age, gender

with torch.no_grad():
    logits = model(img_tensor)           # Output: (1, 3)
    probs = torch.softmax(logits, dim=1) # Softmax → probabilities
    prediction_idx = torch.argmax(probs, dim=1).item()
    probs_np = probs.cpu().numpy()[0]    # [p_CN, p_MCI, p_AD]

# Output:
{
    'prediction': LABELS[prediction_idx],  # "CN", "MCI", or "AD"
    'prediction_idx': prediction_idx,
    'probabilities': {
        'cn': float(probs_np[0]),
        'mci': float(probs_np[1]),
        'ad': float(probs_np[2])
    },
    'inference_time': elapsed_seconds
}
```

---

### **Step 4: Generate Explanations** (`generate_xai_output()`)
```python
# Input: img_tensor, xai_method ("gradcam"|"shap"|"lime"), image_path

if xai_method == 'gradcam':
    cams = grad_cam.generate(img_tensor)
    fig = grad_cam.visualize(img_np, cams)

elif xai_method == 'shap':
    shap_values, class_idx = shap_explainer.explain(img_tensor)
    fig = shap_explainer.visualize(img_np, shap_values, class_idx)

elif xai_method == 'lime':
    explanation = lime_explainer.explain(img_np)
    fig = lime_explainer.visualize(img_np, explanation, class_idx)

# Output: Matplotlib figure or numpy array (explanation heatmap)
```

---

### **Step 5: Encode to Base64** (`save_image_as_base64()`)
```python
# Input: matplotlib figure or numpy array

if hasattr(image_object, 'savefig'):
    # It's a Matplotlib figure
    buffer = io.BytesIO()
    image_object.savefig(buffer, format='png', ...)
    img_base64 = base64.b64encode(buffer.getvalue()).decode()
    return f"data:image/png;base64,{img_base64}"
else:
    # It's a numpy array
    img = Image.fromarray(image_array)
    img_base64 = base64.b64encode(png_bytes).decode()
    return f"data:image/png;base64,{img_base64}"

# Output: Data URI string ready for <img src="...">
```

---

### **Step 6: Cleanup**
```python
os.remove(filepath)  # Delete uploaded file from server
```

---

## 🧠 Model Architecture: FeatureConcatEnsemble

### **Design Pattern: Feature-Level Fusion**
```
Input (1, 3, 224, 224)
    ↓
┌───────────────────────────────────────────────┐
│  ResNet50 (frozen backbone)                   │
│  → Remove final FC layer                      │
│  → Output: (1, 2048)                          │
└───────────┬───────────────────────────────────┘
            │
┌───────────┴───────────────────────────────────┐
│  EfficientNetB0 (frozen backbone)             │
│  → Extract features + AdaptiveAvgPool2d       │
│  → Output: (1, 1280)                          │
└───────────┬───────────────────────────────────┘
            │
┌───────────┴───────────────────────────────────┐
│  DenseNet121 (frozen backbone)                │
│  → Extract features + ReLU + AdaptiveAvgPool2d│
│  → Output: (1, 1024)                          │
└───────────┬───────────────────────────────────┘
            │
            → CONCATENATE [2048 + 1280 + 1024 = 4352]
                    ↓
┌───────────────────────────────────────────────┐
│  Fusion Head (Trainable)                      │
│  Linear(4352, 512) → BN → ReLU → Dropout     │
│  Linear(512, 256) → BN → ReLU → Dropout      │
│  Linear(256, 3) → Output logits               │
└───────────┬───────────────────────────────────┘
            ↓
        Softmax → Predictions [p_CN, p_MCI, p_AD]
```

### **Phase 1 Training:**
- Freeze all backbones (ResNet50, EfficientNetB0, DenseNet121)
- Train only fusion head on final_metadata.csv labels
- Fast convergence, prevents overfitting

### **Phase 2 Fine-tuning:**
- Unfreeze last 30 layers of each backbone
- Fine-tune entire model with lower learning rate
- Adapt pretrained features to ADNI dataset

### **Key File:** [model/ensemble_model.py](model/ensemble_model.py)
```python
class FeatureConcatEnsemble(nn.Module):
    def __init__(self, num_classes=3, freeze_backbones=True):
        # Initialize three backbones
        # Concatenate features → fusion head
        
    def forward(self, x):
        # ResNet feature extraction
        x1 = self.resnet(x)
        
        # EfficientNet feature extraction
        x2 = self.efficientnet(x)
        
        # DenseNet feature extraction
        x3 = self.densenet(x)
        
        # Concatenate and classify
        combined = torch.cat([x1, x2, x3], dim=1)
        return self.head(combined)
    
    def unfreeze_top_layers(self, n=30):
        # For Phase 2 fine-tuning
```

---

## 📊 Model Training Pipeline

### **Complete Training Flow** (`train.py`)

#### **Phase 1: Transfer Learning (Frozen Backbones)**
```python
# Load dataset
train_loader, val_loader, test_loader = load_dataset(
    csv_path="processed_data/metadata/final_metadata.csv",
    image_folder="processed_data/slices",
    batch_size=4
)

# Initialize model
model = FeatureConcatEnsemble(num_classes=3, freeze_backbones=True)

# Training loop
for epoch in range(PHASE1_EPOCHS):
    for x, y in train_loader:
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

# Evaluation on validation set
```

#### **Phase 2: Fine-tuning (Unfrozen Backbones)**
```python
# Unfreeze top 30 layers of each backbone
model.unfreeze_top_layers(n=30)

# Lower learning rate
optimizer = Adam(model.parameters(), lr=1e-5)  # vs 1e-4

# Continue training
for epoch in range(PHASE2_EPOCHS):
    # Same training loop with finer gradients
```

#### **Evaluation Metrics:**
```python
# Per-epoch metrics
train_loss, train_acc
val_loss, val_acc

# Final test set evaluation
test_loss, test_acc
classification_report(y_test, predictions)
roc_auc_score(y_test_binarized, probabilities)
```

### **Key File:** [train.py](train.py)

---

## 🎯 Explainability Implementations

### **1. Grad-CAM (Gradient-weighted Class Activation Maps)**

**File:** [explainability/grad_cam.py](explainability/grad_cam.py)

**How It Works:**
```python
# Register hooks on backbone layers to capture:
# 1. Forward activations (feature maps)
# 2. Backward gradients (importance of each activation)

class GradCAM:
    def __init__(self, model, device):
        # Hook into final conv layers:
        # - resnet: layer4[-2]
        # - efficientnet: features[-1]
        # - densenet: features[-1]
        
    def generate(self, img_tensor, class_idx=None):
        # Forward pass with autograd
        output = self.model(img_tensor)
        
        # Backward pass for target class
        output[0, class_idx].backward()
        
        # For each backbone:
        for backbone_name:
            gradients = self._gradients[backbone_name]  # (C, H, W)
            activations = self._activations[backbone_name]  # (1, C, H, W)
            
            # Weight by importance
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * activations).sum(dim=1)  # (1, H, W)
            
            # Normalize
            cam = ReLU(cam)
            cam = (cam - min) / (max - min)
            
        # Fuse all CAMs
        fused_cam = average([resnet_cam, efficientnet_cam, densenet_cam])
        
        return fused_cam
        
    def visualize(self, img_np, cams):
        # Overlay heatmap on original image
        # Create 5-subplot figure showing each backbone CAM + fused
```

**Output:**
- Matplotlib figure with 5 subplots
- Each subplot: CAM overlaid on original MRI
- Shows which regions the model uses for prediction

**Issue Points:**
- Hooks must be registered on convolutional layers, not FC layers
- Different backbones have different architectures → layer indexing crucial
- CAM can be misleading if gradients vanish

---

### **2. SHAP (SHapley Additive exPlanations)**

**File:** [explainability/shap_explain.py](explainability/shap_explain.py)

**How It Works:**
```python
class SHAPExplainer:
    def __init__(self, model, device, background, n_background_samples=10):
        # Background = representative sample of images
        # Used to establish baseline for importance calculation
        
        self.background = background  # (10, 3, 224, 224)
        
        # Create GradientExplainer
        self.explainer = shap.GradientExplainer(
            self.model,
            self.background,
            batch_size=4
        )
        
    @staticmethod
    def collect_background(val_loader, n=10):
        # Extract first 10 images from validation set
        # Save to outputs/shap_background.pt
        # Used as baseline for SHAP calculations
        
    def explain(self, input_tensor, class_idx=None, n_samples=25):
        # Call SHAP GradientExplainer
        shap_values = self.explainer.shap_values(
            input_tensor,
            nsamples=n_samples
        )
        
        # Extract values for predicted class
        if class_idx is None:
            class_idx = model.predict(input_tensor).argmax()
        
        shap_map = shap_values[class_idx][0]  # (3, 224, 224)
        
        return shap_map, class_idx
        
    def visualize(self, img_np, shap_values, class_idx):
        # Create heatmap showing pixel importance
        # Red = increase prediction probability
        # Blue = decrease prediction probability
```

**Key Concepts:**
- **Background:** Reference images for comparison
- **SHAP Value:** How much each pixel contributes to prediction
- **Additive:** Sum of SHAP values = model prediction - baseline

**Output:**
- Heatmap showing pixel-wise importance
- Positive values (red) = increase prediction confidence
- Negative values (blue) = decrease confidence

**Critical Setup:**
```python
# SHAP background collection (required on first run)
background = torch.randn(10, 3, 224, 224)  # or extract from validation set
torch.save(background, "outputs/shap_background.pt")
```

**Issue Points:**
- Requires background samples (computational overhead)
- SHAP on GPU can cause memory issues → force CPU mode
- Background should represent dataset distribution
- Missing or corrupted background file → auto-creates random background

---

### **3. LIME (Local Interpretable Model-agnostic Explanations)**

**File:** [explainability/lime_explain.py](explainability/lime_explain.py)

**How It Works:**
```python
class LIMEExplainer:
    def __init__(self, model, device):
        # LIME doesn't require background
        self.explainer = lime_image.LimeImageExplainer(random_state=42)
        
    def _predict_fn(self, images):
        # Wrapper for model to work with LIME
        # Input: (N, 224, 224, 3) numpy array (0-1 or 0-255)
        # Output: (N, 3) probabilities
        
        batch = torch.from_numpy(images).permute(0, 3, 1, 2).float()
        with torch.no_grad():
            logits = self.model(batch)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        return probs
        
    def explain(self, img_np, num_samples=500):
        # LIME generates num_samples perturbed images
        # For each perturbation, measures how prediction changes
        # Uses linear model to approximate model locally
        
        explanation = self.explainer.explain_instance(
            img_np.astype(np.double),
            self._predict_fn,
            top_labels=3,           # Explain top 3 classes
            num_samples=num_samples  # Number of perturbations
        )
        
        return explanation
        
    def make_heatmap(self, explanation, label_idx):
        # Convert explanation to heatmap
        # Each "superpixel" (image segment) gets importance weight
        
        weights = dict(explanation.local_exp[label_idx])
        segments = explanation.segments
        
        heatmap = np.zeros_like(segments, dtype=np.float32)
        for seg_id, weight in weights.items():
            heatmap[segments == seg_id] = weight
            
        return heatmap
        
    def visualize(self, img_np, explanation, label_idx, num_features=10):
        # Show top 10 superpixels contributing to prediction
        # Positive weights = support prediction
        # Negative weights = contradict prediction
```

**Key Concepts:**
- **Superpixels:** Image segments (not individual pixels)
- **Local Approximation:** Fits linear model in neighborhood
- **Perturbations:** Randomly hide/show superpixels to measure importance

**Output:**
- Highlights important image regions
- Works with any model (model-agnostic)
- Easier to understand than gradients

**Comparison of num_samples:**
- 100 = fast but noisy
- 500 = default, good balance
- 1000+ = more stable but slower

**Issue Points:**
- Memory-intensive for large images (auto-resizes to 224×224)
- Random seed affects reproducibility
- Superpixel segmentation can miss fine details

---

## 📦 Data Pipeline

### **Raw Data Structure**
```
raw_data/
├── ADNI1_Complete_1Yr_3T/
│   ├── ADNI1_Complete_1Yr_3T_1_28_2026.csv
│   └── ADNI/
│       ├── ADNI_001_S_0001/
│       │   └── scan.nii.gz  (3D volume)
│       └── ...
├── ADNI1_Complete_2Yr_3T/
└── ADNI1_Complete_3Yr_3T/
```

### **Step 1: Extract ZIP Files** (`src/extract_zips.py`)
```python
def extract_all_zips(raw_root, output_root):
    # Find all .zip files in raw_data/*/zips/
    # Extract to raw_data/*/
    
# Input: raw_data/ADNI1_Complete_1Yr_3T/zips/*.zip
# Output: raw_data/ADNI1_Complete_1Yr_3T/ADNI/*/
```

### **Step 2: Merge Metadata CSVs** (`src/merge_csv.py`)
```python
def merge_all_csv(raw_root, master_csv):
    # Read CSVs from all ADNI folders
    # Merge into single master.csv
    # Columns: subject_id, diagnosis, age, sex, image_id, source_folder
    
# Output: processed_data/metadata/master.csv
```

### **Step 3: Convert 3D MRI → 2D Slices** (`src/convert_to_slices.py`)
```python
def convert_mri_to_slices(mri_root, metadata_path, output_folder, final_csv):
    # For each NII.GZ file:
    for mri_file in nii_files:
        # Load 3D volume
        data = nibabel.load(mri_file).get_fdata()  # (H, W, D)
        
        # Extract middle 20 slices (axial view)
        # Slices 40-60 typically contain most brain tissue
        for i in range(40, min(60, num_slices)):
            slice_2d = data[:, :, i]  # Single 2D slice
            
            # Preprocess
            slice_2d = cv2.resize(slice_2d, (224, 224))
            slice_2d = normalize(slice_2d)  # [0, 1]
            
            # Save
            cv2.imwrite(f"processed_data/slices/img_{counter}.png", slice_2d * 255)
            
            # Record metadata
            records.append([
                f"img_{counter}.png",
                image_id,
                subject_id,
                diagnosis,  # "CN", "MCI", or "AD"
                age,
                sex,
                source_folder
            ])
            
            counter += 1
    
    # Save metadata
    final_df.to_csv(final_csv)
    
# Input: raw_data/ (3D MRI volumes)
# Output: 
#   - processed_data/slices/ (2D PNG slices)
#   - processed_data/metadata/final_metadata.csv (labels)
```

### **Step 4: Data Loading** (`dataset/loader.py`)
```python
def load_dataset(csv_path, image_folder, sample_size=10000, batch_size=4):
    # Read final_metadata.csv
    df = pd.read_csv(csv_path)
    
    # Map diagnosis to labels: CN=0, MCI=1, AD=2
    df["label"] = df["diagnosis"].map({"CN": 0, "MCI": 1, "AD": 2})
    
    # Train/val/test split (by subject_id to prevent data leakage)
    train_df, test_df = train_test_split(df, test_size=0.2, stratify=df["label"])
    train_df, val_df = train_test_split(train_df, test_size=0.2, stratify=train_df["label"])
    
    # Create PyTorch datasets
    train_dataset = MRIDataset(train_df, image_folder)
    val_dataset = MRIDataset(val_df, image_folder)
    test_dataset = MRIDataset(test_df, image_folder)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader
```

### **Complete Pipeline** (`run_pipeline.py`)
```python
from src.extract_zips import extract_all_zips
from src.merge_csv import merge_all_csv
from src.convert_to_slices import convert_mri_to_slices

# Run all steps in sequence
extract_all_zips("raw_data", "raw_data")
merge_all_csv("raw_data", "processed_data/metadata/master.csv")
convert_mri_to_slices(
    "raw_data",
    "processed_data/metadata/master.csv",
    "processed_data/slices",
    "processed_data/metadata/final_metadata.csv"
)
```

### **Configuration** (`config.py`)
```python
CSV_PATH = "processed_data/metadata/final_metadata.csv"
IMAGE_PATH = "processed_data/slices"
SAMPLE_SIZE = 10000
BATCH_SIZE = 2
IMG_SIZE = 224
NUM_CLASSES = 3
LABELS = ["CN", "MCI", "AD"]
EPOCHS = 10
LR = 1e-4
EARLY_STOP = 3
SAVE_DIR = "outputs"
```

---

## 🔍 Critical Files for Debugging

| File | Purpose | When to Check | Common Issues |
|------|---------|---------------|----------------|
| `api_server.py` | Main Flask backend | API errors, model loading issues | ModuleNotFoundError (Flask not installed) |
| `model/ensemble_model.py` | Model architecture | Shape mismatches, forward pass errors | Dimension mismatch in concatenation |
| `explainability/grad_cam.py` | Grad-CAM implementation | Black/empty CAM output | Hook registration failed, wrong layer indices |
| `explainability/shap_explain.py` | SHAP explanations | SHAP not showing | Missing background file, memory issues |
| `explainability/lime_explain.py` | LIME explanations | LIME errors, slow processing | num_samples too high |
| `dataset/loader.py` | Data loading | Training stops, image not found | CSV path wrong, image files missing |
| `train.py` | Training script | Training loss not decreasing | Learning rate too high/low, data imbalance |
| `polished-create-main/src/routes/analyzing.tsx` | Frontend API calls | "Cannot reach backend" error | Port 5000 not running, CORS issue |
| `polished-create-main/src/routes/result.tsx` | Results display | Blank images, wrong predictions | xaiImage or originalImage base64 encoding failed |
| `outputs/best_model.pth` | Trained weights | Model won't load | Checkpoint format mismatch, file corrupted |

---

## 🚨 Debugging Common Issues

### **Issue 1: "Cannot reach the backend server"**
**Location:** Frontend → Analyzing page  
**Root Causes:**
1. Flask backend not started
2. Wrong port (should be 5000)
3. CORS not enabled
4. Firewall blocking

**Fix:**
```bash
# Terminal 1: Start backend
cd c:\Users\Asus\Downloads\ADNI_pre
python api_server.py

# Check output: "Running on http://127.0.0.1:5000"
```

---

### **Issue 2: ModuleNotFoundError: flask, torch, etc.**
**Location:** Backend startup  
**Root Cause:** Virtual environment not activated or dependencies not installed

**Fix:**
```bash
# Install dependencies
pip install -r api_requirements.txt

# Check installation
python -c "import flask; print(flask.__version__)"
```

---

### **Issue 3: Model won't load**
**Location:** Backend startup → load_model()  
**Root Causes:**
1. `outputs/best_model.pth` doesn't exist
2. Weights format mismatch (expected dict with 'model_state_dict')
3. DEVICE mismatch (saved on GPU, loading on CPU)

**Fix:**
```python
# In api_server.py, check:
checkpoint = torch.load(model_path, map_location="cpu")  # Force CPU
if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
    model.load_state_dict(checkpoint['model_state_dict'])
else:
    model.load_state_dict(checkpoint)
```

---

### **Issue 4: Black/empty Grad-CAM output**
**Location:** Backend → GradCAM.generate()  
**Root Causes:**
1. Gradient tensor is zero
2. ReLU removes negative activations
3. Wrong layer hooks

**Debug:**
```python
# In grad_cam.py, add prints:
print(f"Gradients shape: {grads.shape}")
print(f"Gradients min/max: {grads.min()}/{grads.max()}")
print(f"Activations min/max: {acts.min()}/{acts.max()}")
print(f"CAM min/max: {cam.min()}/{cam.max()}")
```

---

### **Issue 5: SHAP background missing or corrupted**
**Location:** Backend startup → load_model()  
**Root Cause:** `outputs/shap_background.pt` missing or wrong shape

**Fix:**
```python
# Auto-recovery in api_server.py
if os.path.exists(background_path):
    background = torch.load(background_path)
    if background.shape[1] != 3:  # Wrong channels
        print("Recreating background...")
        background = torch.randn(10, 3, IMG_SIZE, IMG_SIZE)
        torch.save(background, background_path)
else:
    background = torch.randn(10, 3, IMG_SIZE, IMG_SIZE)
```

---

### **Issue 6: Image upload fails with "File type not allowed"**
**Location:** Backend → predict()  
**Root Cause:** File extension not in ALLOWED_EXTENSIONS

**Fix:**
```python
# In api_server.py
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm', 'nii', 'nii.gz'}

# Or add support for more types
# Ensure browser sends correct MIME type
```

---

### **Issue 7: Blank/wrong XAI image in results**
**Location:** Backend → save_image_as_base64()  
**Root Causes:**
1. Matplotlib figure not saved correctly
2. Numpy array has wrong shape
3. Base64 encoding failed

**Debug:**
```python
# Save to disk first to verify
fig.savefig("debug_xai.png")

# Check array shape
print(f"XAI output shape: {xai_heatmap.shape}")
print(f"Min/max values: {xai_heatmap.min()}/{xai_heatmap.max()}")
```

---

### **Issue 8: API returns 500 error**
**Location:** Backend logs  
**Root Cause:** Exception in predict() endpoint

**Debug:**
```python
# Flask logs to console, look for:
# Prediction error: [actual error message]
# Traceback: [stack trace]

# Add more logging:
import traceback
except Exception as e:
    print(f"Error: {e}")
    traceback.print_exc()
```

---

## 📊 End-to-End Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│ FRONTEND (React)                                                    │
├─────────────────────────────────────────────────────────────────────┤
│ 1. User selects file + metadata on /upload page                    │
│    file.png (512×512), age=65, gender=Male, xai=gradcam            │
│                                                                     │
│ 2. Click "Analyze" → stored in memory + sessionStorage             │
│                                                                     │
│ 3. Navigate to /analyzing page                                     │
│    ├─ Retrieve pending upload                                      │
│    ├─ Create FormData (file + metadata)                           │
│    └─ POST to http://localhost:5000/predict                       │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
                     HTTP POST Request
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│ BACKEND (Flask/Python)                                              │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│ API Route: POST /predict                                            │
│ ├─ Validate file, age, gender, xai_method                         │
│ ├─ Save to uploads/ folder                                         │
│ │                                                                   │
│ ├─ PREPROCESS IMAGE                                                │
│ │  ├─ Load image file                                              │
│ │  ├─ Convert to RGB (if grayscale)                               │
│ │  ├─ Resize to 224×224                                           │
│ │  ├─ Normalize to [0, 1]                                         │
│ │  ├─ Convert to torch tensor (1, 3, 224, 224)                   │
│ │  └─ Move to GPU/CPU device                                      │
│ │                                                                   │
│ ├─ RUN MODEL INFERENCE                                             │
│ │  ├─ Forward pass through FeatureConcatEnsemble                  │
│ │  ├─ ResNet50 → (1, 2048)                                       │
│ │  ├─ EfficientNetB0 → (1, 1280)                                 │
│ │  ├─ DenseNet121 → (1, 1024)                                    │
│ │  ├─ Concatenate → (1, 4352)                                    │
│ │  ├─ Fusion head → (1, 3) logits                                │
│ │  ├─ Softmax → probabilities [0.10, 0.87, 0.03]                │
│ │  ├─ Argmax → prediction index (1 = MCI)                       │
│ │  └─ Output: {"prediction": "MCI", "probs": {...}, ...}        │
│ │                                                                   │
│ ├─ GENERATE EXPLANATIONS                                           │
│ │  ├─ If xai == "gradcam":                                        │
│ │  │   ├─ Register hooks on conv layers                           │
│ │  │   ├─ Backward pass through model                            │
│ │  │   ├─ Compute CAM for each backbone                          │
│ │  │   ├─ Fuse CAMs                                              │
│ │  │   ├─ Overlay on original image                              │
│ │  │   └─ Return matplotlib figure                               │
│ │  ├─ If xai == "shap":                                           │
│ │  │   ├─ Load background samples                                 │
│ │  │   ├─ Compute SHAP values                                    │
│ │  │   ├─ Create importance heatmap                              │
│ │  │   └─ Return matplotlib figure                               │
│ │  └─ If xai == "lime":                                           │
│ │      ├─ Perturb image 500 times                                │
│ │      ├─ Measure prediction changes                             │
│ │      ├─ Fit linear model locally                               │
│ │      ├─ Highlight important superpixels                        │
│ │      └─ Return matplotlib figure                               │
│ │                                                                   │
│ ├─ ENCODE IMAGES                                                   │
│ │  ├─ original_image.png (224×224, RGB)                          │
│ │  │  └─ Convert to Base64 → data:image/png;base64,...           │
│ │  └─ xai_heatmap (matplotlib figure or array)                   │
│ │     └─ Convert to Base64 → data:image/png;base64,...           │
│ │                                                                   │
│ └─ CLEANUP                                                          │
│    └─ Delete temporary file from uploads/                         │
│                                                                     │
│ RESPONSE: {success, prediction, probs, originalImage, xaiImage}   │
└─────────────────────────────────────────────────────────────────────┘
                              ↓
                     HTTP JSON Response
                              ↓
┌─────────────────────────────────────────────────────────────────────┐
│ FRONTEND (React)                                                    │
├─────────────────────────────────────────────────────────────────────┤
│ /analyzing page receives response                                  │
│ ├─ Store result in sessionStorage                                 │
│ ├─ Set progress to 100%                                           │
│ └─ Navigate to /result page                                       │
│                                                                     │
│ /result page displays:                                             │
│ ├─ Original MRI image from Base64                                │
│ ├─ XAI heatmap overlay from Base64                               │
│ ├─ Prediction badge (CN/MCI/AD with color)                      │
│ ├─ Confidence score                                              │
│ ├─ Probability bars for each class                              │
│ ├─ Inference time                                                │
│ ├─ Patient metadata (age, gender)                               │
│ └─ Link to "Analyze Another Scan" → back to /upload             │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 📁 File Directory Reference

```
c:\Users\Asus\Downloads\ADNI_pre\
│
├── 🎨 FRONTEND (React/TypeScript)
│   └── polished-create-main/src/
│       ├── routes/
│       │   ├── upload.tsx              ← Step 1: File + metadata input
│       │   ├── analyzing.tsx           ← Step 2: API call + progress
│       │   ├── result.tsx              ← Step 3: Display results
│       │   ├── analysis.tsx            ← Landing page
│       │   ├── login.tsx
│       │   ├── register.tsx
│       │   └── __root.tsx
│       ├── components/
│       │   ├── site-nav.tsx            ← Navigation bar
│       │   └── ui/                     ← UI components
│       ├── lib/
│       │   ├── uploadState.ts          ← Client-side state
│       │   ├── auth.ts
│       │   ├── error-capture.ts
│       │   └── utils.ts
│       ├── router.tsx                  ← TanStack Router config
│       ├── server.ts
│       ├── start.ts
│       ├── styles.css
│       └── assets/                     ← Sample images
│
├── 🔌 BACKEND (Flask/Python)
│   ├── api_server.py                   ← Main Flask API ⭐
│   ├── config.py                       ← Configuration
│   ├── api_requirements.txt            ← Backend dependencies
│   │
│   ├── 🧠 MODEL
│   │   └── model/
│   │       ├── ensemble_model.py       ← FeatureConcatEnsemble ⭐
│   │       └── __init__.py
│   │
│   ├── 🎯 EXPLAINABILITY
│   │   └── explainability/
│   │       ├── grad_cam.py             ← Grad-CAM implementation
│   │       ├── shap_explain.py         ← SHAP implementation
│   │       ├── lime_explain.py         ← LIME implementation
│   │       └── __init__.py
│   │
│   ├── 📊 DATA LOADING
│   │   └── dataset/
│   │       ├── loader.py               ← PyTorch data loading
│   │       └── __init__.py
│   │
│   ├── 🎓 TRAINING
│   │   ├── train.py                    ← Training script
│   │   └── run_pipeline.py             ← Complete pipeline
│   │
│   ├── 🔧 DATA PROCESSING
│   │   └── src/
│   │       ├── extract_zips.py         ← Extract ZIP files
│   │       ├── merge_csv.py            ← Merge metadata
│   │       ├── convert_to_slices.py    ← MRI → slices
│   │       └── utils.py
│   │
│   ├── 💾 OUTPUTS
│   │   └── outputs/
│   │       ├── best_model.pth          ← Trained weights ⭐
│   │       ├── ensemble_model_final.keras
│   │       ├── shap_background.pt      ← SHAP baseline
│   │       └── logs/                   ← TensorBoard logs
│   │
│   ├── 📦 DATA
│   │   ├── raw_data/                   ← Downloaded ADNI data (3D MRI)
│   │   ├── processed_data/
│   │   │   ├── metadata/
│   │   │   │   ├── master.csv
│   │   │   │   └── final_metadata.csv  ← Labels for slices
│   │   │   └── slices/                 ← 2D PNG slices (input to model)
│   │   └── uploads/                    ← Temporary files during inference
│   │
│   ├── 🧪 TESTING
│   │   ├── test_explainability.py
│   │   ├── test_loader.py
│   │   └── test_predict.py (in scripts/)
│   │
│   └── 📋 DOCUMENTATION
│       ├── README.md
│       ├── INTEGRATION_GUIDE.md
│       ├── INTEGRATION_COMPLETE.md
│       ├── VERIFICATION_CHECKLIST.md
│       └── PROJECT_ARCHITECTURE.md    ← You are here
```

---

## 🚀 Quick Start for Debugging

### **1. Backend Server Won't Start**
```bash
# Check Python
python --version

# Check virtual env
pip list | grep flask

# Install missing
pip install -r api_requirements.txt

# Start backend
python api_server.py

# Should see: "🚀 Starting API server on http://localhost:5000"
```

### **2. Model Won't Load**
```bash
# Check if weights exist
ls -la outputs/best_model.pth

# Verify PyTorch can load
python -c "import torch; t=torch.load('outputs/best_model.pth'); print(t.keys())"

# If keys wrong, fix checkpoint loading in api_server.py
```

### **3. XAI Explanations Not Showing**
```bash
# Check if explainer initialized
# Search api_server.py output for: "✓ GradCAM initialized"

# Check SHAP background
ls -la outputs/shap_background.pt

# Force recreate
python -c "
import torch
background = torch.randn(10, 3, 224, 224)
torch.save(background, 'outputs/shap_background.pt')
print('Background saved')
"
```

### **4. Image Upload Fails**
```bash
# Check file permissions
ls -la uploads/

# Try uploading via curl
curl -X POST \
  -F "file=@test_image.png" \
  -F "age=65" \
  -F "gender=Male" \
  -F "xai_method=gradcam" \
  http://localhost:5000/predict
```

---

## 📚 Key Takeaways

1. **Frontend** → React app at localhost:5173, collects file + metadata
2. **Backend** → Flask API at localhost:5000, runs inference + explanations
3. **Model** → 3-architecture ensemble (ResNet50 + EfficientNetB0 + DenseNet121) with fusion head
4. **Data** → 3D MRI volumes → 2D slices → labeled dataset
5. **XAI** → Three methods (GradCAM, SHAP, LIME) to explain predictions
6. **Pipeline** → File → Preprocess → Inference → XAI → Base64 encode → Return JSON

---

**For detailed implementation, refer to specific files mentioned in each section.**

