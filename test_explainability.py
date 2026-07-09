# test_explainability.py

import os
import torch
import numpy as np
import matplotlib.pyplot as plt

from dataset.loader import load_dataset
from model.ensemble_model import FeatureConcatEnsemble

from explainability.grad_cam import GradCAM
from explainability.lime_explain import LIMEExplainer
from explainability.shap_explain import SHAPExplainer


# =========================================================
# PATHS
# =========================================================

CSV_PATH = "processed_data/metadata/final_metadata.csv"

IMAGE_FOLDER = "processed_data/slices"

MODEL_PATH = "outputs/best_model.pth"


# =========================================================
# DEVICE
# =========================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"🔥 Using device: {DEVICE}")


# =========================================================
# OUTPUT DIRECTORY
# =========================================================

os.makedirs("outputs", exist_ok=True)


# =========================================================
# LOAD MODEL
# =========================================================

print("\n🔄 Loading model...")

model = FeatureConcatEnsemble(num_classes=3)

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.to(DEVICE)
model.eval()

print("✅ Model loaded successfully")


# =========================================================
# LOAD DATASET
# =========================================================

print("\n🔄 Loading dataset...")

loaders = load_dataset(
    csv_path=CSV_PATH,
    image_folder=IMAGE_FOLDER,
    batch_size=1
)

print(f"✅ load_dataset returned {len(loaders)} items")

train_loader = loaders[0]
val_loader = loaders[1]

print("✅ Dataset loaded successfully")


# =========================================================
# GET MRI SAMPLE
# =========================================================

imgs, labels = next(iter(val_loader))

img_tensor = imgs[0].unsqueeze(0).to(DEVICE)

img_np = imgs[0].permute(1, 2, 0).cpu().numpy()

# normalize image for visualization
img_np = (
    img_np - img_np.min()
) / (
    img_np.max() - img_np.min() + 1e-8
)

print("✅ MRI sample loaded")
print("Tensor shape:", img_tensor.shape)


# =========================================================
# MODEL PREDICTION
# =========================================================

LABELS = ["CN", "MCI", "AD"]

print("\n🔄 Testing prediction...")

with torch.no_grad():

    output = model(img_tensor)

    probs = torch.softmax(output, dim=1)

    pred = torch.argmax(probs, dim=1).item()

print(f"✅ Prediction: {LABELS[pred]}")
print(f"✅ Probabilities: {probs.cpu().numpy()[0]}")


# =========================================================
# TEST GRADCAM
# =========================================================

print("\n🔥 Testing GradCAM...")

try:

    gradcam = GradCAM(model, DEVICE)

    cams = gradcam.generate(img_tensor)

    fig = gradcam.visualize(
        img_np,
        cams,
        save_path="outputs/test_gradcam.png"
    )

    plt.close(fig)

    print("✅ GradCAM SUCCESS")
    print("📁 outputs/test_gradcam.png")

except Exception as e:

    print("❌ GradCAM FAILED")
    print(e)


# =========================================================
# TEST LIME
# =========================================================

print("\n🔥 Testing LIME...")

try:

    lime_exp = LIMEExplainer(model, DEVICE)

    explanation = lime_exp.explain(
        img_np,
        num_samples=100
    )

    fig = lime_exp.visualize(
        img_np,
        explanation,
        label_idx=pred,
        save_path="outputs/test_lime.png"
    )

    plt.close(fig)

    print("✅ LIME SUCCESS")
    print("📁 outputs/test_lime.png")

except Exception as e:

    print("❌ LIME FAILED")
    print(e)


# =========================================================
# TEST SHAP
# =========================================================

print("\n🔥 Testing SHAP...")

try:

    background = SHAPExplainer.collect_background(
        val_loader,
        n=5
    )

    shap_exp = SHAPExplainer(
        model,
        DEVICE,
        background,
        fast_mode=True
    )

    shap_values, class_idx = shap_exp.explain(
        img_tensor,
        n_samples=10
    )

    fig = shap_exp.visualize(
        img_np,
        shap_values,
        class_idx,
        labels=LABELS,
        save_path="outputs/test_shap.png"
    )

    plt.close(fig)

    print("✅ SHAP SUCCESS")
    print("📁 outputs/test_shap.png")

except Exception as e:

    import traceback
    print("❌ SHAP FAILED")
    traceback.print_exc()


# =========================================================
# DONE
# =========================================================

print("\n🎉 ALL EXPLAINABILITY MODULES TESTED")