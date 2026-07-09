import os
import torch
import numpy as np
from PIL import Image
from explainability.shap_explain import SHAPExplainer
from model.ensemble_model import FeatureConcatEnsemble

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'outputs')
os.makedirs(OUTPUT_DIR, exist_ok=True)

img_path = os.path.join(os.path.dirname(__file__), '..', 'processed_data', 'slices', 'img_0.png')
img = Image.open(img_path).convert('RGB').resize((224, 224))
img_np = np.array(img, dtype=np.float32) / 255.0

model = FeatureConcatEnsemble(num_classes=3, freeze_backbones=False)
background = torch.randn(10, 3, 224, 224)
explainer = SHAPExplainer(model, 'cpu', background, fast_mode=True)

# Use a random positive-only style SHAP map for comparison
shap_values = np.random.randn(3, 224, 224).astype(np.float32)

save_path = os.path.join(OUTPUT_DIR, 'test_shap_compare.png')
saved = explainer.visualize(img_np, shap_values, class_idx=0, save_path=save_path)
print('Saved paths:')
print(saved)
for key, path in saved.items():
    print(f'{key}: {path}')
