# Data & Component Flow Diagrams

## 1. Complete Request Lifecycle

```
USER INTERACTION
    ↓
┌───────────────────────────────────────────────────────────────┐
│ FRONTEND: /upload page                                        │
├───────────────────────────────────────────────────────────────┤
│ Components:                                                   │
│ ├─ FileInput (dropzone)                                      │
│ ├─ AgeInput (40-100)                                         │
│ ├─ GenderSelect (Male/Female)                               │
│ └─ XAIMethodSelect (gradcam/shap/lime)                      │
│                                                              │
│ State Management:                                            │
│ ├─ file: File (in memory)                                  │
│ ├─ age: number                                              │
│ ├─ gender: string                                           │
│ └─ xai: string                                              │
│                                                              │
│ On Submit:                                                  │
│ 1. Validate inputs (client-side)                           │
│ 2. Call setPendingUpload(file, meta)                       │
│ 3. Store backup in sessionStorage                          │
│ 4. Navigate to /analyzing                                  │
└──────────────────┬──────────────────────────────────────────┘
                   │ Memory State Passed
                   ↓
┌───────────────────────────────────────────────────────────────┐
│ FRONTEND: /analyzing page                                     │
├───────────────────────────────────────────────────────────────┤
│ On Mount (useEffect):                                        │
│ 1. Call getPendingUpload()                                  │
│ 2. If null, redirect to /upload                            │
│ 3. Create FormData:                                         │
│    - Append file blob                                       │
│    - Append age string                                      │
│    - Append gender string                                   │
│    - Append xai_method string                              │
│                                                              │
│ 4. Start progress simulation (0% → 95%)                     │
│ 5. Fetch POST to http://localhost:5000/predict             │
│                                                              │
│ Render:                                                      │
│ ├─ Animated spinner                                         │
│ ├─ Progress bar [0% =============> 95%]                     │
│ ├─ Processing stages checklist                             │
│ └─ Error handling:                                          │
│    ├─ TypeError "Failed to fetch" → Backend not running    │
│    ├─ JSON error field → API error                         │
│    └─ Network error → Connection lost                      │
└──────────────────┬──────────────────────────────────────────┘
                   │ FormData + HTTP POST
                   │
                   HTTP Network
                   ↓ Port 5000
                   
┌───────────────────────────────────────────────────────────────┐
│ BACKEND: Flask API                                            │
├───────────────────────────────────────────────────────────────┤
│ Route: POST /predict                                         │
│                                                              │
│ VALIDATION PHASE (Line 310-340)                             │
│ ├─ Check file exists                                        │
│ ├─ Check filename not empty                                │
│ ├─ Check file extension allowed                            │
│ ├─ Parse age (convert to int)                              │
│ ├─ Validate age 40-100                                     │
│ ├─ Parse gender                                            │
│ ├─ Validate gender in ['Male', 'Female']                   │
│ ├─ Parse xai_method                                        │
│ └─ Default xai_method to 'gradcam' if invalid              │
│                                                              │
│ FILE HANDLING PHASE (Line 341-347)                          │
│ ├─ Generate unique filename (UUID-based)                   │
│ ├─ Save to uploads/ folder                                 │
│ └─ Store filepath for processing                           │
│                                                              │
│ PREPROCESSING PHASE                                         │
│ └─ preprocess_image(filepath):                             │
│    ├─ Image.open(filepath)                                 │
│    ├─ .convert('RGB')                                      │
│    ├─ .resize((224, 224))                                  │
│    ├─ Normalize to [0, 1]                                  │
│    ├─ Permute to (C, H, W)                                 │
│    ├─ torch.from_numpy() → tensor                          │
│    ├─ .unsqueeze(0) → add batch dimension                  │
│    ├─ .to(DEVICE) → move to GPU/CPU                        │
│    └─ Output: (1, 3, 224, 224) tensor                      │
│                                                              │
│ INFERENCE PHASE                                             │
│ └─ run_inference(img_tensor, age, gender):                │
│    ├─ model.eval() - disable dropout/BN                   │
│    ├─ torch.no_grad() - disable gradients                 │
│    ├─ Forward pass through ensemble:                      │
│    │  ├─ ResNet50: (1, 2048)                              │
│    │  ├─ EfficientNetB0: (1, 1280)                        │
│    │  ├─ DenseNet121: (1, 1024)                           │
│    │  └─ Concatenate: (1, 4352)                           │
│    ├─ Fusion head: (1, 3) logits                          │
│    ├─ torch.softmax() → probabilities                     │
│    ├─ torch.argmax() → class index                        │
│    ├─ Output: {prediction, probs, inference_time}         │
│    └─ Time recorded with time.time()                      │
│                                                              │
│ XAI GENERATION PHASE                                        │
│ └─ generate_xai_output(img_tensor, xai, filepath):        │
│                                                              │
│    IF xai == 'gradcam':                                    │
│    ├─ grad_cam.generate(img_tensor)                       │
│    │  ├─ Register hooks on conv layers                    │
│    │  ├─ Forward pass with autograd                       │
│    │  ├─ output[0, class_idx].backward()                  │
│    │  ├─ Compute weights: gradients.mean(dim=(2,3))       │
│    │  ├─ CAM = weights * activations                      │
│    │  ├─ Fuse 3 backbone CAMs                             │
│    │  └─ Return dict: {resnet, efficientnet, densenet,    │
│    │                    fused, class_idx, probs}           │
│    ├─ grad_cam.visualize(img_np, cams)                    │
│    │  ├─ Create 5-subplot matplotlib figure               │
│    │  ├─ Overlay each CAM on original image               │
│    │  ├─ alpha-blend heatmap + image                      │
│    │  └─ Return matplotlib figure object                  │
│                                                              │
│    ELIF xai == 'shap':                                     │
│    ├─ shap_explainer.explain(img_tensor)                  │
│    │  ├─ Load background samples                          │
│    │  ├─ shap.GradientExplainer.shap_values()             │
│    │  ├─ Extract values for predicted class               │
│    │  └─ Return (shap_map, class_idx)                     │
│    ├─ shap_explainer.visualize()                          │
│    │  ├─ Create heatmap showing importance                │
│    │  ├─ Red = increase prediction                        │
│    │  ├─ Blue = decrease prediction                       │
│    │  └─ Return matplotlib figure object                  │
│                                                              │
│    ELIF xai == 'lime':                                     │
│    ├─ lime_explainer.explain(img_np)                      │
│    │  ├─ Segment image into superpixels                   │
│    │  ├─ Perturb 500 times                                │
│    │  ├─ Measure prediction changes                       │
│    │  ├─ Fit linear model locally                         │
│    │  └─ Return explanation object                        │
│    ├─ lime_explainer.visualize()                          │
│    │  ├─ Get top 10 superpixels                           │
│    │  ├─ Mark boundaries                                  │
│    │  ├─ Overlay on image                                 │
│    │  └─ Return matplotlib figure object                  │
│                                                              │
│ IMAGE ENCODING PHASE                                        │
│ ├─ load_rgb_image_np(filepath):                            │
│ │  └─ Load original image, resize, normalize               │
│ ├─ save_rgb_image_as_base64(filepath):                     │
│ │  ├─ Load image → PNG bytes                              │
│ │  ├─ base64.b64encode()                                  │
│ │  └─ Return: data:image/png;base64,...                   │
│ └─ save_image_as_base64(matplotlib_fig):                  │
│    ├─ fig.savefig(buffer, format='png')                   │
│    ├─ base64.b64encode(buffer)                            │
│    └─ Return: data:image/png;base64,...                   │
│                                                              │
│ RESPONSE ASSEMBLY PHASE                                     │
│ └─ Build JSON response:                                    │
│    {                                                        │
│      "success": true,                                      │
│      "fileName": "scan.png",                              │
│      "fileSize": 123456,                                  │
│      "age": 65,                                           │
│      "gender": "Male",                                    │
│      "xai": "gradcam",                                    │
│      "completedAt": "2026-05-16T10:30:00Z",              │
│      "inferenceSec": 2.45,                               │
│      "prediction": "MCI",                                │
│      "predictionLabel": "Mild Cognitive Impairment",     │
│      "confidence": 0.87,                                 │
│      "probs": {                                          │
│        "cn": 0.10,                                       │
│        "mci": 0.87,                                      │
│        "ad": 0.03                                        │
│      },                                                  │
│      "originalImage": "data:image/png;base64,...",      │
│      "xaiImage": "data:image/png;base64,..."             │
│    }                                                       │
│                                                              │
│ CLEANUP PHASE                                              │
│ └─ os.remove(filepath) - Delete temp file                │
│                                                              │
│ EXCEPTION HANDLING                                          │
│ └─ If error anywhere above:                              │
│    └─ Return {"error": "msg", "success": false} + 500    │
└──────────────────┬──────────────────────────────────────────┘
                   │ JSON Response
                   │ HTTP 200/500
                   ↑ Port 5000
                   │
                   HTTP Network
                   │
┌───────────────────────────────────────────────────────────────┐
│ FRONTEND: /analyzing page (continued)                        │
├───────────────────────────────────────────────────────────────┤
│ Response Handling:                                           │
│ 1. Check response.ok                                        │
│ 2. Parse JSON                                              │
│ 3. Store to sessionStorage("neuroclear_result", JSON)     │
│ 4. Clear sessionStorage("neuroclear_pending")             │
│ 5. Call clearPendingUpload()                              │
│ 6. Set progress to 100%                                   │
│ 7. setTimeout(() => navigate("/result"), 400ms)           │
│                                                              │
│ Error Handling:                                             │
│ 1. Catch fetch errors                                      │
│ 2. Display error message                                   │
│ 3. Show "Try Again" button linking to /upload              │
└──────────────────┬──────────────────────────────────────────┘
                   │ Navigation
                   ↓
┌───────────────────────────────────────────────────────────────┐
│ FRONTEND: /result page                                       │
├───────────────────────────────────────────────────────────────┤
│ On Mount:                                                   │
│ 1. Read from sessionStorage("neuroclear_result")           │
│ 2. If null, redirect to /upload                           │
│ 3. Parse JSON and set state                               │
│                                                              │
│ Render Left Column:                                         │
│ ├─ Original MRI Image                                      │
│ │  └─ <img src={result.originalImage} />                  │
│ ├─ XAI Heatmap Overlay                                     │
│ │  └─ <img src={result.xaiImage} />                       │
│ ├─ Model Info Card                                         │
│ │  └─ FeatureConcatEnsemble (ResNet50+...)                │
│ ├─ Inference Time Card                                     │
│ │  └─ {result.inferenceSec.toFixed(2)}s                   │
│ └─ XAI Details Card                                        │
│    └─ Display {xaiName[result.xai]} with heatmap          │
│                                                              │
│ Render Right Column:                                        │
│ ├─ Prediction Badge (color by class)                      │
│ │  ├─ CN = green (#10b981)                               │
│ │  ├─ MCI = amber (#f59e0b)                              │
│ │  └─ AD = rose (#ef4444)                                │
│ ├─ Confidence Score                                        │
│ │  └─ {max(result.probs).toFixed(2)}%                    │
│ ├─ Probability Bars                                        │
│ │  ├─ CN: [=========>           ] 10%                    │
│ │  ├─ MCI: [=======================>] 87%                │
│ │  └─ AD: [>                    ] 3%                     │
│ ├─ Patient Metadata                                        │
│ │  ├─ Age: {result.age}                                  │
│ │  └─ Gender: {result.gender}                            │
│ ├─ File Info                                              │
│ │  ├─ Name: {result.fileName}                            │
│ │  └─ Size: {(result.fileSize/1024/1024).toFixed(2)} MB  │
│ └─ Timestamp                                              │
│    └─ Completed at {new Date(result.completedAt)}        │
│                                                              │
│ Actions:                                                   │
│ ├─ "Analyze Another Scan" → Link to /upload               │
│ ├─ "Download Report" (future)                            │
│ └─ "Share Results" (future)                              │
└───────────────────────────────────────────────────────────────┘
    ↓
USER SEES RESULTS
```

---

## 2. Model Architecture Data Flow

```
INPUT: (1, 3, 224, 224) RGB Image Tensor
├─ Batch size = 1
├─ Channels = 3 (RGB)
├─ Height = 224 pixels
└─ Width = 224 pixels
    │
    ├─────────────────────────────────────────────────────┐
    │                                                     │
    ↓                                                     ↓
┌──────────────────┐                              ┌──────────────────┐
│    ResNet50      │                              │ EfficientNetB0   │
│ (Frozen Phase 1) │                              │ (Frozen Phase 1) │
├──────────────────┤                              ├──────────────────┤
│ Conv(3, 64, 7)   │                              │ Conv(3, 32, 3)   │
│ ↓                │                              │ ↓                │
│ MaxPool          │                              │ DepthwiseConv    │
│ ↓                │                              │ ↓                │
│ ResBlock×3       │                              │ ResBlocks×16     │
│ ↓                │                              │ ↓                │
│ ResBlock×4       │ (layer4[-2] hook)           │ ConvHead         │
│ ↓                │                              │ AdaptiveAvgPool2d│
│ ResBlock×6       │                              │ ↓                │
│ ↓                │                              │ Flatten          │
│ ResBlock×3       │                              └──────────────────┘
│ ↓                │                                     ↓
│ AdaptiveAvgPool2d│                              (1, 1280) features
│ ↓                │
│ Flatten          │
└──────────────────┘
        ↓
   (1, 2048)
   features
        │
        │                                              ┌──────────────────┐
        │                                              │   DenseNet121    │
        │                                              │ (Frozen Phase 1) │
        │                                              ├──────────────────┤
        │                                              │ Conv(3, 64, 7)   │
        │                                              │ ↓                │
        │                                              │ MaxPool          │
        │                                              │ ↓                │
        │                                              │ DenseBlock×6     │
        │                                              │ ↓                │
        │                                              │ DenseBlock×12    │
        │                                              │ ↓                │
        │                                              │ DenseBlock×24    │
        │                                              │ ↓                │
        │                                              │ DenseBlock×16    │
        │                                              │ ↓                │
        │                                              │ BN+ReLU          │
        │                                              │ ↓                │
        │                                              │ AdaptiveAvgPool2d│
        │                                              │ ↓                │
        │                                              │ Flatten          │
        │                                              └──────────────────┘
        │                                                     ↓
        │                                                (1, 1024)
        │                                                features
        │
        └──────────────┬──────────────────────────┬───────────────┘
                       │                          │
              Concatenate all features
                       │
                  (1, 4352) tensor
                       │
        ┌──────────────────────────────────┐
        │    FUSION HEAD (Trainable)       │
        ├──────────────────────────────────┤
        │ Linear(4352, 512)                │
        │ ↓                                │
        │ BatchNorm1d(512)                 │
        │ ↓                                │
        │ ReLU()                           │
        │ ↓                                │
        │ Dropout(0.4)                     │
        │ ↓                                │
        │ Linear(512, 256)                 │
        │ ↓                                │
        │ BatchNorm1d(256)                 │
        │ ↓                                │
        │ ReLU()                           │
        │ ↓                                │
        │ Dropout(0.3)                     │
        │ ↓                                │
        │ Linear(256, 3)                   │
        │ ↓                                │
        │ (1, 3) logits                    │
        └──────────────────────────────────┘
                       │
                Softmax(dim=1)
                       │
            (1, 3) Probabilities
                       │
      ┌────────────────┼────────────────┐
      ↓                ↓                ↓
   p(CN)           p(MCI)           p(AD)
   0.10             0.87             0.03
      │                ↓                │
      │           MAX → MCI (class 1)   │
      └────────────────┬────────────────┘
                       │
                 PREDICTION: MCI
```

---

## 3. State Management Flow

```
┌─────────────────────────────────────────────────────────┐
│ CLIENT-SIDE STATE (uploadState.ts)                     │
├─────────────────────────────────────────────────────────┤
│                                                         │
│ let pendingUpload: {file: File, meta: {...}} | null  │
│                                                         │
│ setPendingUpload(file, meta)                          │
│ ├─ Called in: upload.tsx (on submit)                  │
│ └─ Stores file and metadata in memory                 │
│                                                         │
│ getPendingUpload()                                     │
│ ├─ Called in: analyzing.tsx (on mount)                │
│ └─ Returns pending upload or null                     │
│                                                         │
│ clearPendingUpload()                                   │
│ ├─ Called in: analyzing.tsx (after success)           │
│ └─ Clears memory state                                │
│                                                         │
└─────────────────────────────────────────────────────────┘
      ↓ Backup to ↓
┌─────────────────────────────────────────────────────────┐
│ SESSION STORAGE (Browser)                             │
├─────────────────────────────────────────────────────────┤
│                                                         │
│ neuroclear_pending = JSON string                       │
│ {                                                      │
│   fileName: "scan.png",                               │
│   fileSize: 123456,                                   │
│   age: 65,                                            │
│   gender: "Male",                                     │
│   xai: "gradcam"                                      │
│ }                                                      │
│                                                         │
│ → Used if page refreshes during upload                │
│ → Cleared after successful prediction                 │
│                                                         │
│ neuroclear_result = JSON string                       │
│ {                                                      │
│   success: true,                                      │
│   fileName: "scan.png",                               │
│   prediction: "MCI",                                  │
│   probs: {cn: 0.10, mci: 0.87, ad: 0.03},            │
│   originalImage: "data:image/png;base64,...",         │
│   xaiImage: "data:image/png;base64,...",              │
│   ... more fields ...                                 │
│ }                                                      │
│                                                         │
│ → Used to display results                             │
│ → Persists until user navigates away                  │
│                                                         │
└─────────────────────────────────────────────────────────┘
      ↓ Parse & ↓ Set React State
┌─────────────────────────────────────────────────────────┐
│ RESULT PAGE STATE (result.tsx)                         │
├─────────────────────────────────────────────────────────┤
│                                                         │
│ const [r, setR] = useState<Result | null>(null)       │
│                                                         │
│ type Result = {                                        │
│   fileName: string                                    │
│   fileSize: number                                    │
│   age: number                                         │
│   gender: string                                      │
│   xai: "gradcam" | "shap" | "lime"                   │
│   completedAt: string                                 │
│   inferenceSec: number                                │
│   prediction: "CN" | "MCI" | "AD"                    │
│   predictionLabel: string                             │
│   confidence: number                                  │
│   probs: {cn, mci, ad}                               │
│   originalImage: string (base64)                      │
│   xaiImage: string (base64)                           │
│ }                                                      │
│                                                         │
│ useEffect(() => {                                     │
│   const raw = sessionStorage.getItem("neuroclear_..") │
│   if (!raw) redirect to /upload                       │
│   setR(JSON.parse(raw))                               │
│ }, [])                                                │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 4. Explainability Method Comparison

```
                    GradCAM           SHAP            LIME
┌────────────────────────────────────────────────────────────┐
│ CONCEPT                                                   │
├────────────────────────────────────────────────────────────┤
│ Gradient-weighted    Shapley values   Local linear      │
│ Class Activation     (coalitional)    approximation     │
│ Maps                 game theory      (perturbation)    │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ HOW IT WORKS                                              │
├────────────────────────────────────────────────────────────┤
│ 1. Forward pass      1. Load background   1. Segment img │
│ 2. Select class      2. Compute SHAP      2. Perturb     │
│ 3. Backward pass     3. Aggregate values  3. Predict     │
│ 4. Weight features   4. Create heatmap    4. Fit linear  │
│ 5. Fuse CAMs                             5. Extract     │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ OUTPUT TYPE                                               │
├────────────────────────────────────────────────────────────┤
│ Heatmap showing       Heatmap showing       Highlighted    │
│ which regions model   pixel importance      superpixels   │
│ uses for each class   (red=increase,        (segments)    │
│                       blue=decrease)                       │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ SPEED                                                     │
├────────────────────────────────────────────────────────────┤
│ Fast (~0.2-0.5s)    Medium (~1-2s)    Slow (~5-10s)    │
│                                                           │
│ (1 forward +        (Multiple forward   (500+ model     │
│  1 backward pass)    passes)             calls)          │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ INTERPRETABILITY                                          │
├────────────────────────────────────────────────────────────┤
│ Easy to understand   Model-agnostic   Most human-        │
│ (where model looks)  (works with any  friendly (shows    │
│                      model)           actual regions)    │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ THEORETICAL BASIS                                         │
├────────────────────────────────────────────────────────────┤
│ Computer vision     Game theory &     Information theory │
│ & gradient flows    cooperative games (local surrogates) │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ BEST USE CASE                                             │
├────────────────────────────────────────────────────────────┤
│ Quick diagnosis      Detailed analysis Research/study   │
│ in production        of importance     with time         │
└────────────────────────────────────────────────────────────┘

┌────────────────────────────────────────────────────────────┐
│ VISUALIZATION (after /predict returns)                    │
├────────────────────────────────────────────────────────────┤
│                                                           │
│ GradCAM:                                                │
│ ┌──────────┬──────────┬──────────┬──────────┬─────────┐ │
│ │ Original │ ResNet50 │ EfficNet │ DenseNet │ Fused   │ │
│ │ Image    │ CAM      │ CAM      │ CAM      │ CAM     │ │
│ │          │ Overlay  │ Overlay  │ Overlay  │ Overlay │ │
│ └──────────┴──────────┴──────────┴──────────┴─────────┘ │
│                                                           │
│ SHAP:                                                   │
│ ┌─────────────────────────────────────────────────────┐ │
│ │ Original Image overlaid with importance heatmap    │ │
│ │ Red = increase prediction confidence              │ │
│ │ Blue = decrease prediction confidence             │ │
│ └─────────────────────────────────────────────────────┘ │
│                                                           │
│ LIME:                                                   │
│ ┌─────────────────────────────────────────────────────┐ │
│ │ Original Image with superpixel boundaries marked   │ │
│ │ Highlighted regions = contribute to prediction    │ │
│ └─────────────────────────────────────────────────────┘ │
│                                                           │
└────────────────────────────────────────────────────────────┘
```

---

## 5. Error Handling Flow

```
┌──────────────────────────────────────────────────────────┐
│ BACKEND: VALIDATION ERRORS (Line 310-340)              │
├──────────────────────────────────────────────────────────┤
│                                                          │
│ 'file' not in request.files                             │
│ ├─ Status: 400                                          │
│ └─ Response: {"error": "No file provided"}              │
│                                                          │
│ file.filename == ''                                     │
│ ├─ Status: 400                                          │
│ └─ Response: {"error": "No file selected"}              │
│                                                          │
│ not allowed_file(file.filename)                         │
│ ├─ Status: 400                                          │
│ └─ Response: {"error": "File type not allowed"}         │
│                                                          │
│ age < 40 or age > 100                                   │
│ ├─ Status: 400                                          │
│ └─ Response: {"error": "Age must be between..."}        │
│                                                          │
│ gender not in ['Male', 'Female']                        │
│ ├─ Status: 400                                          │
│ └─ Response: {"error": "Invalid gender"}                │
│                                                          │
│ xai_method not valid                                    │
│ ├─ Status: n/a (auto-corrects)                         │
│ └─ Default to 'gradcam'                                │
│                                                          │
└──────────────────────────────────────────────────────────┘
                       ↓
         Frontend Error Handler
         └─ Display error message
            in /analyzing page
                       ↓
         Show "Try Again" button
         └─ Navigate to /upload

┌──────────────────────────────────────────────────────────┐
│ BACKEND: PROCESSING ERRORS (Line 280-300)              │
├──────────────────────────────────────────────────────────┤
│                                                          │
│ preprocess_image() raises ValueError                    │
│ ├─ Cause: Image file corrupted/unsupported              │
│ └─ Response: 500 + {"error": str(e)}                    │
│                                                          │
│ run_inference() raises Exception                        │
│ ├─ Cause: Model error, memory issue                     │
│ └─ Response: 500 + {"error": str(e)}                    │
│                                                          │
│ generate_xai_output() fails                             │
│ ├─ Cause: Explainer not initialized                     │
│ └─ Fallback to placeholder heatmap                      │
│                                                          │
│ save_image_as_base64() fails                            │
│ ├─ Cause: Image encoding error                          │
│ └─ Return None (image not included)                     │
│                                                          │
│ Any other Exception                                      │
│ ├─ Caught by except clause (Line 378)                   │
│ └─ Response: 500 + {"error": str(e)}                    │
│                                                          │
└──────────────────────────────────────────────────────────┘
                       ↓
         Return 500 Status Code
                       ↓
┌──────────────────────────────────────────────────────────┐
│ FRONTEND: NETWORK ERROR HANDLER                         │
├──────────────────────────────────────────────────────────┤
│                                                          │
│ if (!response.ok):                                      │
│ ├─ Status 4xx or 5xx                                   │
│ ├─ Parse error response JSON                           │
│ └─ throw new Error(errorData.error)                    │
│                                                          │
│ TypeError: Failed to fetch                             │
│ ├─ Cause: Backend not running / network issue          │
│ └─ Message: "Cannot reach backend server..."           │
│                                                          │
│ JSON.parse() fails                                      │
│ ├─ Cause: Response not valid JSON                       │
│ └─ Generic error message                               │
│                                                          │
└──────────────────────────────────────────────────────────┘
                       ↓
         Display Error in UI
         ├─ Show error message
         ├─ Red background (#fecaca)
         └─ "Try Again" button
                       ↓
         User clicks "Try Again"
         └─ Navigate to /upload
            to retry submission
```

---

## 6. Data Flow: From File to Prediction

```
FILE INPUT (user uploads scan.png, 512×512 JPG)
    ↓
BROWSER (JavaScript)
├─ File stored in HTML file input
├─ Read as binary blob
└─ Append to FormData
    ↓
HTTP POST /predict
├─ URL: http://localhost:5000/predict
├─ Method: POST
├─ Content-Type: multipart/form-data
├─ Body:
│  ├─ file: <binary>
│  ├─ age: "65"
│  ├─ gender: "Male"
│  └─ xai_method: "gradcam"
    ↓
FLASK (Python)
├─ Receive form data
├─ Parse multipart stream
└─ Extract fields
    ↓
VALIDATION
├─ file exists? ✓
├─ filename not empty? ✓
├─ extension allowed? ✓
├─ age valid? ✓
├─ gender valid? ✓
└─ xai_method valid? ✓
    ↓
FILE STORAGE
├─ Generate UUID: a1b2c3d4_scan.png
├─ Save to: uploads/a1b2c3d4_scan.png
└─ Create path: "uploads/a1b2c3d4_scan.png"
    ↓
IMAGE PREPROCESSING
├─ Read from disk: PIL.Image.open()
├─ Convert to RGB: .convert('RGB')
├─ Resize: resize((224, 224))
├─ Data type: np.float32
├─ Normalize: / 255.0 → [0, 1]
├─ Shape transform: (H, W, C) → (C, H, W)
├─ Batch dimension: (3, 224, 224) → (1, 3, 224, 224)
├─ Move to device: .to(DEVICE) → GPU/CPU
└─ Output: torch.Tensor shape (1, 3, 224, 224)
    ↓
MODEL INFERENCE (FeatureConcatEnsemble)
├─ Backbone 1: ResNet50
│  ├─ Input: (1, 3, 224, 224)
│  ├─ Processing: Conv7×7 → MaxPool → ResBlocks
│  └─ Output: (1, 2048)
├─ Backbone 2: EfficientNetB0
│  ├─ Input: (1, 3, 224, 224)
│  ├─ Processing: Conv3×3 → DepthwiseConvs → ResBlocks
│  └─ Output: (1, 1280)
├─ Backbone 3: DenseNet121
│  ├─ Input: (1, 3, 224, 224)
│  ├─ Processing: Conv7×7 → DenseBlocks
│  └─ Output: (1, 1024)
├─ Concatenate: [2048 + 1280 + 1024] = (1, 4352)
├─ Fusion Head:
│  ├─ Linear(4352, 512) → (1, 512)
│  ├─ BatchNorm1d(512)
│  ├─ ReLU() → (1, 512)
│  ├─ Dropout(0.4)
│  ├─ Linear(512, 256) → (1, 256)
│  ├─ BatchNorm1d(256)
│  ├─ ReLU() → (1, 256)
│  ├─ Dropout(0.3)
│  └─ Linear(256, 3) → (1, 3) logits
├─ Softmax: → (1, 3) probabilities
├─ Extract: [0.10, 0.87, 0.03]
├─ Argmax: class_idx = 1
└─ Label: LABELS[1] = "MCI"
    ↓
EXPLAINABILITY METHOD
├─ If gradcam:
│  ├─ Register hooks
│  ├─ Backward pass
│  ├─ Compute importance weights
│  ├─ Generate CAM per backbone
│  ├─ Fuse 3 CAMs
│  └─ Create 5-subplot figure
├─ If shap:
│  ├─ Load background samples
│  ├─ Compute SHAP values
│  ├─ Create importance heatmap
│  └─ Create matplotlib figure
└─ If lime:
   ├─ Segment image
   ├─ Perturb 500 times
   ├─ Fit linear model
   └─ Create matplotlib figure
    ↓
IMAGE ENCODING
├─ Original image:
│  ├─ Load from disk
│  ├─ Resize to 224×224
│  ├─ Convert to PNG bytes
│  ├─ Base64 encode
│  └─ Prepend "data:image/png;base64,"
├─ XAI explanation:
│  ├─ If matplotlib figure:
│  │  ├─ Save to BytesIO buffer
│  │  ├─ Base64 encode
│  │  └─ Prepend "data:image/png;base64,"
│  └─ If numpy array:
│     ├─ Convert to PIL Image
│     ├─ Save to BytesIO
│     ├─ Base64 encode
│     └─ Prepend "data:image/png;base64,"
    ↓
JSON RESPONSE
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
  "originalImage": "data:image/png;base64,iVBORw0KG...",
  "xaiImage": "data:image/png;base64,iVBORw0KG..."
}
    ↓
CLEANUP
└─ Delete temporary file: os.remove("uploads/a1b2c3d4_scan.png")
    ↓
HTTP 200 Response
├─ Status: 200 OK
├─ Content-Type: application/json
└─ Body: JSON response above
    ↓
BROWSER
├─ Receive response
├─ Parse JSON
├─ Store to sessionStorage
├─ Navigate to /result
    ↓
DISPLAY RESULTS
├─ Show original image from base64
├─ Show XAI heatmap from base64
├─ Display prediction badge
├─ Show confidence score
├─ Display probability bars
└─ Show patient metadata
```

---

**This document provides visual representations of all major data flows and component interactions in the ADNI Neuroclear system.**

