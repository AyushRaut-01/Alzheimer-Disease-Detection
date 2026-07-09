# Critical Functions Reference Guide

## Backend Functions (Python)

### API Endpoints (api_server.py)

#### **GET /health**
```python
@app.route('/health', methods=['GET'])
def health():
    """Health check - verify backend is running and model loaded."""
    
    Returns:
        {
            'status': 'ok',
            'device': str(DEVICE),           # 'cuda' or 'cpu'
            'model_loaded': bool             # True if model initialized
        }
```
**Use Case:** Debugging, connectivity check  
**Called by:** Frontend on app load

---

#### **POST /predict** ⭐ MAIN ENDPOINT
```python
@app.route('/predict', methods=['POST'])
def predict():
    """
    Main inference endpoint.
    
    Request (multipart/form-data):
        file: FileStorage                   # MRI image
        age: int                           # 40-100
        gender: str                        # "Male" or "Female"
        xai_method: str                    # "gradcam", "shap", or "lime"
    
    Returns:
        {
            'success': bool,
            'fileName': str,
            'fileSize': int,
            'age': int,
            'gender': str,
            'xai': str,
            'completedAt': str,            # ISO timestamp
            'inferenceSec': float,
            'prediction': str,             # "CN", "MCI", or "AD"
            'predictionLabel': str,
            'confidence': float,           # 0-1
            'probs': {
                'cn': float,
                'mci': float,
                'ad': float
            },
            'originalImage': str,          # Base64 data URI
            'xaiImage': str               # Base64 data URI
        }
    
    Status Codes:
        200: Success
        400: Validation error (bad file, invalid age, etc)
        500: Processing error
    """
```
**Use Case:** Main prediction request from frontend  
**Workflow:**
1. Validate inputs
2. Save uploaded file
3. Preprocess image
4. Run inference
5. Generate XAI explanation
6. Encode images to base64
7. Clean up temp files
8. Return JSON

---

#### **GET /model-info**
```python
@app.route('/model-info', methods=['GET'])
def model_info():
    """Get model configuration and architecture info."""
    
    Returns:
        {
            'model': 'FeatureConcatEnsemble',
            'architectures': ['ResNet50', 'EfficientNetB0', 'DenseNet121'],
            'num_classes': 3,
            'labels': ["CN", "MCI", "AD"],
            'image_size': 224,
            'xai_methods': ['gradcam', 'shap', 'lime']
        }
```
**Use Case:** Frontend fetches model details  
**Called by:** Frontend on app initialization

---

### Core Processing Functions (api_server.py)

#### **load_model()**
```python
def load_model():
    """
    Load ensemble model and all explainers on server startup.
    
    Initializes global variables:
        model: FeatureConcatEnsemble instance
        grad_cam: GradCAM explainer
        shap_explainer: SHAPExplainer instance
        lime_explainer: LIMEExplainer instance
    
    Workflow:
        1. Instantiate FeatureConcatEnsemble
        2. Load weights from outputs/best_model.pth
        3. Move to device (GPU/CPU)
        4. Set to eval mode
        5. Initialize GradCAM hooks
        6. Load SHAP background or create new
        7. Initialize LIME explainer
    
    Side Effects:
        Prints status messages to console
        Creates outputs/shap_background.pt if missing
    """
```
**Called:** Once on server startup  
**Error Handling:** Gracefully continues if explainers fail

---

#### **preprocess_image(image_path: str) → torch.Tensor**
```python
def preprocess_image(image_path):
    """
    Convert image file to PyTorch tensor.
    
    Args:
        image_path: str, path to image file
    
    Returns:
        torch.Tensor: shape (1, 3, 224, 224)
                     - Batch size = 1
                     - Channels = 3 (RGB)
                     - Height, Width = 224
                     - Values normalized to [0, 1]
    
    Raises:
        ValueError: If image cannot be loaded or processed
    
    Processing Steps:
        1. Load image with PIL
        2. Convert to RGB (handles grayscale)
        3. Resize to 224×224
        4. Convert to numpy, dtype float32
        5. Normalize by dividing by 255.0
        6. Transpose to (C, H, W) format
        7. Convert to torch tensor
        8. Add batch dimension with unsqueeze(0)
        9. Move to device (GPU/CPU)
    """
```
**Called by:** predict() endpoint  
**Time Complexity:** O(image_size²) for resize  
**Memory:** ~30 MB per image (224×224×3)

---

#### **run_inference(image_tensor, age, gender) → dict**
```python
def run_inference(image_tensor, age, gender):
    """
    Run model forward pass and get predictions.
    
    Args:
        image_tensor: torch.Tensor shape (1, 3, 224, 224)
        age: int, patient age (currently unused in model)
        gender: str, patient gender (currently unused in model)
    
    Returns:
        {
            'prediction': str,              # "CN", "MCI", or "AD"
            'prediction_idx': int,          # 0, 1, or 2
            'probabilities': {
                'cn': float,                # P(CN)
                'mci': float,               # P(MCI)
                'ad': float                 # P(AD)
            },
            'inference_time': float         # Seconds
        }
    
    Processing:
        1. Set model to eval mode
        2. Disable gradients with torch.no_grad()
        3. Forward pass through model
        4. Apply softmax to get probabilities
        5. Find argmax to get prediction class
        6. Measure elapsed time
    
    Note:
        - Age and gender are parsed but not used in current model
        - Model was trained on image features only
        - Future versions may incorporate clinical features
    """
```
**Called by:** predict() endpoint  
**Time Complexity:** O(1) - fixed model size  
**Typical Time:** 0.5-1.0 seconds on GPU

---

#### **generate_xai_output(image_tensor, xai_method, image_path) → figure**
```python
def generate_xai_output(image_tensor, xai_method, image_path):
    """
    Generate explainability visualization based on selected method.
    
    Args:
        image_tensor: torch.Tensor shape (1, 3, 224, 224)
        xai_method: str, one of ['gradcam', 'shap', 'lime']
        image_path: str, path to original image file
    
    Returns:
        Matplotlib figure object or numpy array (heatmap)
    
    Workflow by method:
        
        if xai_method == 'gradcam':
            ├─ Call grad_cam.generate()
            └─ Call grad_cam.visualize()
            
        elif xai_method == 'shap':
            ├─ Call shap_explainer.explain()
            └─ Call shap_explainer.visualize()
            
        elif xai_method == 'lime':
            ├─ Call lime_explainer.explain()
            ├─ Predict class index
            └─ Call lime_explainer.visualize()
    
    Error Handling:
        - If explainer not initialized: return placeholder
        - If exception: return Gaussian heatmap fallback
    
    Time Complexity:
        - GradCAM: ~0.2-0.5s
        - SHAP: ~1-2s
        - LIME: ~5-10s
    """
```
**Called by:** predict() endpoint  
**Error Fallback:** generate_placeholder_heatmap()

---

#### **save_image_as_base64(image_object) → str**
```python
def save_image_as_base64(image_object):
    """
    Convert image (numpy array or matplotlib figure) to base64 data URI.
    
    Args:
        image_object: 
            - Matplotlib figure object (has savefig method)
            - Numpy array (uint8 or float32)
    
    Returns:
        str: Data URI like "data:image/png;base64,iVBORw0KG..."
    
    Encoding Process:
        1. If matplotlib figure:
           ├─ savefig to BytesIO buffer
           ├─ Reset buffer position
           └─ Base64 encode buffer contents
           
        2. If numpy array:
           ├─ Convert to PIL Image
           ├─ Save to BytesIO as PNG
           ├─ Reset buffer
           └─ Base64 encode
    
    Returns:
        "data:image/png;base64,{base64_encoded_string}"
    
    Used by Frontend:
        <img src={base64_string} />
    """
```
**Called by:** predict() endpoint  
**Output Size:** Typically 200-500 KB per image

---

#### **load_rgb_image_np(image_path: str) → np.ndarray**
```python
def load_rgb_image_np(image_path):
    """
    Load image and return as normalized RGB numpy array.
    
    Args:
        image_path: str, path to image file
    
    Returns:
        np.ndarray: shape (224, 224, 3), dtype float32, values [0, 1]
    
    Processing:
        1. Load with PIL
        2. Convert to RGB
        3. Resize to 224×224
        4. Normalize to [0, 1]
    """
```
**Called by:** generate_xai_output()  
**Used for:** XAI methods that work with numpy arrays

---

### Model Architecture (model/ensemble_model.py)

#### **class FeatureConcatEnsemble(nn.Module)**
```python
class FeatureConcatEnsemble(nn.Module):
    """
    Feature concatenation ensemble combining 3 architectures.
    
    Architectures:
        - ResNet50 (output: 2048 features)
        - EfficientNetB0 (output: 1280 features)
        - DenseNet121 (output: 1024 features)
    
    Total features after concat: 4352
    
    Methods:
        
        def __init__(self, num_classes=3, freeze_backbones=True):
            '''
            Initialize ensemble.
            
            Args:
                num_classes: int, number of output classes (3 for CN/MCI/AD)
                freeze_backbones: bool, freeze backbone weights (Phase 1)
            '''
        
        def forward(self, x):
            '''
            Forward pass through ensemble.
            
            Args:
                x: torch.Tensor shape (B, 3, 224, 224)
            
            Returns:
                torch.Tensor shape (B, num_classes)
                Raw logits (no softmax applied here)
            
            Processing:
                1. x1 = ResNet50(x) → (B, 2048)
                2. x2 = EfficientNetB0(x) → (B, 1280)
                3. x3 = DenseNet121(x) → (B, 1024)
                4. combined = concat([x1, x2, x3]) → (B, 4352)
                5. logits = fusion_head(combined) → (B, 3)
            '''
        
        def unfreeze_top_layers(self, n=30):
            '''
            Unfreeze last n layers of each backbone (Phase 2).
            
            Args:
                n: int, number of layers to unfreeze
            '''
    """
```
**Used by:** Backend inference, training  
**Weights File:** outputs/best_model.pth

---

### Explainability: Grad-CAM (explainability/grad_cam.py)

#### **class GradCAM**
```python
class GradCAM:
    """
    Gradient-weighted Class Activation Maps for 3 backbones.
    
    Methods:
        
        def __init__(self, model, device):
            '''
            Initialize Grad-CAM with hook registration.
            
            Registers forward and backward hooks on:
                - model.resnet[-2] (last residual block)
                - model.efficientnet[-1] (last conv layer)
                - model.densenet[-1] (last conv layer)
            '''
        
        def generate(self, img_tensor, class_idx=None):
            '''
            Generate CAM for each backbone.
            
            Args:
                img_tensor: torch.Tensor shape (1, 3, 224, 224)
                class_idx: int, target class index (None = predicted class)
            
            Returns:
                {
                    'resnet': np.ndarray shape (224, 224),
                    'efficientnet': np.ndarray shape (224, 224),
                    'densenet': np.ndarray shape (224, 224),
                    'fused': np.ndarray shape (224, 224),
                    'class_idx': int,
                    'probs': np.ndarray shape (3,)
                }
            
            Algorithm:
                1. Forward pass with gradient tracking
                2. Backward pass for target class
                3. For each backbone:
                   - weights = gradients.mean(dim=(2,3))
                   - CAM = (weights * activations).sum(dim=1)
                   - Normalize to [0, 1]
                   - Resize to (224, 224)
                4. Fuse CAMs by averaging
            '''
        
        def visualize(self, img_np, cams, labels=LABELS):
            '''
            Create visualization with 5 subplots.
            
            Args:
                img_np: np.ndarray shape (224, 224, 3)
                cams: dict from generate()
                labels: list of class names
            
            Returns:
                matplotlib.figure.Figure
            
            Subplots:
                1. Original image
                2. ResNet50 CAM overlay
                3. EfficientNetB0 CAM overlay
                4. DenseNet121 CAM overlay
                5. Fused CAM overlay
            '''
        
        @staticmethod
        def overlay(img_np, cam, alpha=0.45):
            '''Apply CAM heatmap overlay to image.'''
    """
```
**Speed:** ~0.2-0.5 seconds  
**Output:** 5-subplot matplotlib figure  
**Used by:** XAI generation in /predict

---

### Explainability: SHAP (explainability/shap_explain.py)

#### **class SHAPExplainer**
```python
class SHAPExplainer:
    """
    SHAP (Shapley Additive exPlanations) explainer using gradient method.
    
    Methods:
        
        def __init__(self, model, device, background, n_background_samples=10):
            '''
            Initialize SHAP explainer.
            
            Args:
                model: nn.Module, trained model
                device: torch.device, GPU or CPU
                background: torch.Tensor shape (N, 3, 224, 224)
                           Reference images for baseline
                n_background_samples: int, max background images to use
            
            Creates: shap.GradientExplainer(model, background)
            '''
        
        def explain(self, input_tensor, class_idx=None, n_samples=25):
            '''
            Compute SHAP values for input.
            
            Args:
                input_tensor: torch.Tensor shape (B, 3, 224, 224)
                class_idx: int, target class (None = predicted)
                n_samples: int, number of perturbation samples
            
            Returns:
                (shap_map, class_idx)
                - shap_map: np.ndarray shape (3, 224, 224) or (224, 224)
                - class_idx: int, class being explained
            
            Algorithm:
                1. Resize input to 224×224 if needed
                2. Call explainer.shap_values()
                3. Extract values for target class
                4. Return importance map
            '''
        
        def visualize(self, img_np, shap_values, class_idx, labels=LABELS):
            '''
            Create SHAP visualization.
            
            Args:
                img_np: np.ndarray shape (224, 224, 3)
                shap_values: np.ndarray importance scores
                class_idx: int, class index
                labels: list of class names
            
            Returns:
                matplotlib.figure.Figure
            
            Visualization:
                - Red regions: increase prediction confidence
                - Blue regions: decrease prediction confidence
                - White: neutral
            '''
        
        @staticmethod
        def collect_background(val_loader, n=10, save_path="outputs/shap_background.pt"):
            '''
            Extract background samples from validation set.
            
            Used during training to create baseline.
            '''
    """
```
**Speed:** ~1-2 seconds  
**Background:** 10 images from validation set  
**Output:** Single matplotlib figure  
**Used by:** XAI generation in /predict

---

### Explainability: LIME (explainability/lime_explain.py)

#### **class LIMEExplainer**
```python
class LIMEExplainer:
    """
    LIME (Local Interpretable Model-agnostic Explanations) explainer.
    
    Methods:
        
        def __init__(self, model, device):
            '''
            Initialize LIME explainer.
            
            Creates lime_image.LimeImageExplainer() instance.
            '''
        
        def _predict_fn(self, images):
            '''
            Wrapper function for LIME to call model.
            
            Args:
                images: np.ndarray shape (N, 224, 224, 3) or (N, H, W, 3)
            
            Returns:
                np.ndarray shape (N, num_classes) with probabilities
            
            Workflow:
                1. Convert numpy to torch tensor
                2. Permute to (N, 3, H, W)
                3. Forward pass through model
                4. Apply softmax
                5. Return as numpy probabilities
            '''
        
        def explain(self, img_np, num_samples=500):
            '''
            Generate LIME explanation.
            
            Args:
                img_np: np.ndarray shape (224, 224, 3)
                num_samples: int, number of perturbed images to generate
                           higher = more stable but slower
            
            Returns:
                lime.lime_image.Explanation object
            
            Algorithm:
                1. Segment image into superpixels
                2. Generate num_samples perturbations
                   (randomly show/hide superpixels)
                3. For each perturbation, predict with model
                4. Fit linear model: perturbed → prediction
                5. Extract importance weights
            '''
        
        def make_heatmap(self, explanation, label_idx):
            '''Convert LIME explanation to heatmap array.'''
        
        def visualize(self, img_np, explanation, label_idx, num_features=10):
            '''
            Create visualization showing top contributing superpixels.
            
            Args:
                img_np: np.ndarray original image
                explanation: lime.Explanation object
                label_idx: int, class to visualize
                num_features: int, top N features to highlight
            
            Returns:
                matplotlib.figure.Figure
            
            Visualization:
                - Mark boundaries of important superpixels
                - Positive weight = support prediction
                - Negative weight = contradict prediction
            '''
    """
```
**Speed:** ~5-10 seconds (slowest)  
**Perturbations:** 500 by default  
**Output:** Single matplotlib figure  
**Used by:** XAI generation in /predict  
**Advantage:** Model-agnostic, human-friendly

---

### Data Loading (dataset/loader.py)

#### **class MRIDataset(torch.utils.data.Dataset)**
```python
class MRIDataset(Dataset):
    """
    PyTorch Dataset for MRI slices.
    
    Methods:
        
        def __init__(self, df, image_folder, img_size=224):
            '''
            Initialize dataset from dataframe.
            
            Args:
                df: pd.DataFrame with columns:
                    - 'image': filename
                    - 'label': class index (0=CN, 1=MCI, 2=AD)
                image_folder: str, path to image directory
                img_size: int, target image size (224)
            '''
        
        def __len__(self):
            '''Return number of samples.'''
            return len(self.df)
        
        def __getitem__(self, idx):
            '''
            Get sample at index.
            
            Returns:
                (image_tensor, label_tensor)
                - image: torch.Tensor shape (3, 224, 224), dtype float32
                         values [0, 1]
                - label: torch.Tensor scalar, dtype long
            
            Processing:
                1. Read image path from dataframe
                2. Load with cv2.imread()
                3. Convert BGR → RGB
                4. Resize to 224×224
                5. Normalize by dividing by 255
                6. Convert to torch tensor (3, 224, 224)
                7. Map diagnosis string to label int
                8. Return (image, label)
            '''
    """
```
**Used by:** Training pipeline (train.py)

---

#### **def load_dataset(csv_path, image_folder, ...) → (train_loader, val_loader, test_loader, class_weights, y_test)**
```python
def load_dataset(
    csv_path,
    image_folder,
    sample_size=10000,
    balance=False,
    img_size=224,
    batch_size=2,
    num_workers=0
):
    """
    Load ADNI dataset and create data loaders.
    
    Args:
        csv_path: str, path to final_metadata.csv
        image_folder: str, path to processed slices
        sample_size: int, max samples to load
        balance: bool, balance classes (not implemented)
        img_size: int, target image size
        batch_size: int, batch size for loaders
        num_workers: int, data loading workers
    
    Returns:
        (train_loader, val_loader, test_loader, class_weights, y_test)
        
        train_loader: DataLoader for training set
        val_loader: DataLoader for validation set
        test_loader: DataLoader for test set
        class_weights: torch.Tensor, weights for cross-entropy
        y_test: np.ndarray, test set labels
    
    Workflow:
        1. Read CSV
        2. Check for required columns
        3. Map diagnosis → labels (CN=0, MCI=1, AD=2)
        4. Drop rows with missing data
        5. Subsample if sample_size provided
        6. Compute class weights
        7. Split by subject_id (avoid data leakage!)
           - 60% train
           - 20% validation
           - 20% test
        8. Create MRIDataset instances
        9. Create DataLoaders
        10. Return all components
    
    Data Leakage Prevention:
        - Uses GroupShuffleSplit by subject_id
        - Ensures all slices from same patient go to same split
    """
```
**Used by:** train.py  
**Prevents:** Data leakage between splits

---

### Training (train.py)

#### **def train_one_epoch() → (loss, accuracy)**
```python
def train_one_epoch():
    """
    Train model for one epoch.
    
    Workflow:
        1. Set model to train mode
        2. Initialize accumulators (loss, correct, total)
        3. For each batch:
           ├─ Move data to device
           ├─ Zero gradients
           ├─ Forward pass
           ├─ Compute loss (CrossEntropyLoss)
           ├─ Backward pass
           ├─ Gradient clipping (max norm = 1.0)
           ├─ Optimizer step
           └─ Accumulate metrics
        4. Return average loss and accuracy
    
    Returns:
        (epoch_loss, epoch_accuracy)
    """
```
**Called by:** run_phase()  
**Time:** ~5-15 minutes per epoch (depending on GPU)

---

#### **def evaluate(loader) → (loss, accuracy, predictions, probabilities)**
```python
def evaluate(loader):
    """
    Evaluate model on dataset without gradients.
    
    Args:
        loader: DataLoader with validation/test data
    
    Returns:
        (epoch_loss, epoch_accuracy, predictions, probabilities)
        
        predictions: np.ndarray shape (N,) class indices
        probabilities: np.ndarray shape (N, 3) softmax values
    
    Used by:
        - Validation during training
        - Final test set evaluation
        - Computing metrics (AUC, F1, etc)
    """
```
**Called by:** run_phase()

---

### Data Processing (src/extract_zips.py, src/merge_csv.py, src/convert_to_slices.py)

#### **def extract_all_zips(raw_root, output_root)**
```python
def extract_all_zips(raw_root, output_root):
    """
    Extract all ZIP files from ADNI folders.
    
    Args:
        raw_root: str, path to raw_data/
        output_root: str, path to extract to
    
    Finds: raw_root/*/zips/*.zip
    Extracts to: output_root/*/
    
    Used by: run_pipeline.py (Step 1)
    """
```

---

#### **def merge_all_csv(raw_root, master_csv)**
```python
def merge_all_csv(raw_root, master_csv):
    """
    Merge all ADNI metadata CSVs into single master CSV.
    
    Finds: raw_root/*/*.csv
    Outputs: master_csv (e.g., processed_data/metadata/master.csv)
    
    Columns:
        - subject_id
        - image_id
        - diagnosis (CN, MCI, AD)
        - age
        - sex
        - source_folder
    
    Used by: run_pipeline.py (Step 2)
    """
```

---

#### **def convert_mri_to_slices(mri_root, metadata_path, output_folder, final_csv)**
```python
def convert_mri_to_slices(mri_root, metadata_path, output_folder, final_csv):
    """
    Convert 3D MRI volumes to 2D slices.
    
    Args:
        mri_root: str, path to extracted MRI volumes
        metadata_path: str, path to master.csv
        output_folder: str, path to save slices
        final_csv: str, path to save final metadata
    
    For each NII/NII.GZ file:
        1. Load 3D volume (nibabel)
        2. Extract slices 40-60 (middle of brain)
        3. For each slice:
           ├─ Resize to 224×224
           ├─ Normalize to [0, 1]
           ├─ Save as PNG
           └─ Record metadata
    
    Output:
        processed_data/slices/img_*.png (2D images)
        processed_data/metadata/final_metadata.csv (labels)
    
    Used by: run_pipeline.py (Step 3)
    """
```

---

## Frontend Functions (TypeScript/React)

### Upload Form (polished-create-main/src/routes/upload.tsx)

#### **Component: UploadPage**
```typescript
function UploadPage() {
    // State
    const [file, setFile] = useState<File | null>(null);
    const [age, setAge] = useState("");
    const [gender, setGender] = useState("");
    const [xai, setXai] = useState<"gradcam" | "shap" | "lime">("gradcam");
    const [err, setErr] = useState<string | null>(null);
    
    // Validation & Submission
    function submit(e: React.FormEvent):
        1. Validate file selected
        2. Validate age 40-100
        3. Validate gender selected
        4. Call setPendingUpload(file, metadata)
        5. Store backup to sessionStorage
        6. Navigate to /analyzing
    
    // UI Elements
    - File dropzone (drag & drop)
    - Age input (number 40-100)
    - Gender select (Male/Female)
    - XAI method select (gradcam/shap/lime)
    - Submit button
    - Error message display
```

---

### API Call (polished-create-main/src/routes/analyzing.tsx)

#### **Function: submitToAPI (inside useEffect)**
```typescript
useEffect(() => {
    const submitToAPI = async () => {
        try {
            // Get pending upload
            const pending = getPendingUpload();
            
            // Create FormData
            const formData = new FormData();
            formData.append("file", file);
            formData.append("age", String(age));
            formData.append("gender", gender);
            formData.append("xai_method", xai);
            
            // Fetch with error handling
            const response = await fetch(
                "http://localhost:5000/predict",
                {
                    method: "POST",
                    body: formData
                }
            );
            
            // Handle response
            if (!response.ok) {
                const errorData = await response.json();
                throw new Error(errorData.error);
            }
            
            const result = await response.json();
            
            // Store result
            sessionStorage.setItem(
                "neuroclear_result",
                JSON.stringify(result)
            );
            
            // Navigate to results
            navigate({ to: "/result" });
            
        } catch (error) {
            // Handle errors
            if (error instanceof TypeError && 
                error.message === 'Failed to fetch') {
                setError("Cannot reach backend server...");
            } else if (error instanceof Error) {
                setError(error.message);
            }
        }
    };
    
    submitToAPI();
}, [navigate]);
```

---

### Results Display (polished-create-main/src/routes/result.tsx)

#### **Component: ResultPage**
```typescript
function ResultPage() {
    type Result = {
        fileName: string;
        fileSize: number;
        age: number;
        gender: string;
        xai: "gradcam" | "shap" | "lime";
        completedAt: string;
        inferenceSec: number;
        prediction: "CN" | "MCI" | "AD";
        predictionLabel: string;
        confidence: number;
        probs: { cn: number; mci: number; ad: number };
        originalImage?: string;   // Base64 data URI
        xaiImage?: string;        // Base64 data URI
    };
    
    const [r, setR] = useState<Result | null>(null);
    
    useEffect(() => {
        // Load from sessionStorage
        const raw = sessionStorage.getItem("neuroclear_result");
        if (!raw) navigate({ to: "/upload" });
        
        setR(JSON.parse(raw));
    }, [navigate]);
    
    // Render sections
    - Left Column: Original image, XAI heatmap, metadata
    - Right Column: Prediction badge, confidence, prob bars
```

---

### State Management (polished-create-main/src/lib/uploadState.ts)

#### **Volatile State Store**
```typescript
let pendingUpload: Pending = null;

export const setPendingUpload = (
    file: File | null,
    meta?: { fileName: string; fileSize: number; age: number; gender: string; xai: string }
) => {
    if (!file || !meta) {
        pendingUpload = null;
    } else {
        pendingUpload = { file, meta };
    }
};

export const getPendingUpload = (): Pending => {
    return pendingUpload;
};

export const clearPendingUpload = () => {
    pendingUpload = null;
};
```

**Purpose:** In-memory state for file + metadata  
**Lifetime:** Single page session  
**Backup:** sessionStorage for page refresh recovery

---

## Configuration Files

### Backend Config (config.py)
```python
CSV_PATH = "processed_data/metadata/final_metadata.csv"
IMAGE_PATH = "processed_data/slices"
SAMPLE_SIZE = 10000        # Training set size
BATCH_SIZE = 2             # Mini-batch size
IMG_SIZE = 224             # Target image dimension
NUM_CLASSES = 3            # CN, MCI, AD
LABELS = ["CN", "MCI", "AD"]
EPOCHS = 10
LR = 1e-4                  # Learning rate
EARLY_STOP = 3             # Early stopping patience
SAVE_DIR = "outputs"
```

### API Requirements (api_requirements.txt)
```
flask==2.3.3
flask-cors==4.0.0
torch
torchvision
pillow
numpy
```

---

## Key Constants

### In api_server.py
```python
NUM_CLASSES = 3
LABELS = ["CN", "MCI", "AD"]
IMG_SIZE = 224
MAX_FILE_SIZE = 100 * 1024 * 1024  # 100MB
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm', 'nii', 'nii.gz'}
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

---

**This reference guide provides quick access to all critical functions with their signatures, workflows, and usage patterns.**

