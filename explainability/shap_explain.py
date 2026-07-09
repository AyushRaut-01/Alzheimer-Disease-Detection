# explainability/shap_explain.py

import os
import cv2
import shap
import torch
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


class SHAPExplainer:

    def __init__(
        self,
        model,
        device,
        background,
        n_background_samples=10,
        fast_mode=True
    ):

        if fast_mode and device == "cuda":
            device = "cpu"

        self.model = model.to(device).eval()

        self.device = device

        self.fast_mode = fast_mode

        if not isinstance(background, torch.Tensor):
            background = torch.tensor(
                background,
                dtype=torch.float32
            )

        if len(background) > n_background_samples:

            idx = np.random.choice(
                len(background),
                n_background_samples,
                replace=False
            )

            background = background[idx]

        self.background = background.to(device).float()

        self.explainer = shap.GradientExplainer(
            self.model,
            self.background,
            batch_size=4
        )

    @staticmethod
    def collect_background(
        val_loader,
        n=10,
        save_path="outputs/shap_background.pt"
    ):

        os.makedirs(
            os.path.dirname(save_path),
            exist_ok=True
        )

        collected = []

        total = 0

        for imgs, _ in val_loader:

            collected.append(imgs.float())

            total += imgs.size(0)

            if total >= n:
                break

        background = torch.cat(collected, dim=0)[:n]

        torch.save(background, save_path)

        return background

    def explain(
        self,
        input_tensor,
        class_idx=None,
        n_samples=25
    ):

        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)

        input_tensor = input_tensor.float()

        original_size = input_tensor.shape[-2:]

        if self.fast_mode and original_size[0] > 224:

            input_small = torch.nn.functional.interpolate(
                input_tensor,
                size=(224, 224),
                mode="bilinear",
                align_corners=False
            )

        else:
            input_small = input_tensor

        input_small = input_small.to(self.device)

        shap_values = self.explainer.shap_values(
            input_small,
            nsamples=n_samples
        )

        if class_idx is None:
            with torch.no_grad():
                output = self.model(input_small)
                class_idx = output.argmax().item()

        if isinstance(shap_values, list):
            shap_map = shap_values[class_idx][0]
        else:
            shap_map = shap_values[0]

        if self.fast_mode and original_size[0] > 224:

            shap_tensor = torch.from_numpy(
                shap_map
            ).float().unsqueeze(0)

            shap_tensor = torch.nn.functional.interpolate(
                shap_tensor,
                size=original_size,
                mode="bilinear",
                align_corners=False
            )

            shap_map = shap_tensor.squeeze().numpy()

        return shap_map, class_idx

    def visualize(
        self,
        img_np,
        shap_values,
        class_idx,
        labels=["CN", "MCI", "AD"],
        save_path=None
    ):
        # Ensure numpy array and correct shape for the image
        if isinstance(img_np, torch.Tensor):
            img_np = img_np.cpu().numpy()

        img_np = np.array(img_np)

        # Convert CHW -> HWC if necessary
        if img_np.ndim == 3 and img_np.shape[0] in (1, 3, 4) and img_np.shape[2] not in (1, 3, 4):
            img_np = np.transpose(img_np, (1, 2, 0))

        # Convert grayscale to RGB
        if img_np.ndim == 2:
            img_np = np.stack([img_np] * 3, axis=-1)

        # Normalize to 0-1 floats
        if img_np.max() > 1.0:
            img_np = img_np / 255.0

        img_np = img_np.astype(np.float32)

        if isinstance(shap_values, list):
            shap_values = shap_values[class_idx] if class_idx is not None else shap_values[0]

        # Use positive-only SHAP values for the overlay.
        if shap_values.ndim == 2:
            heatmap = np.maximum(shap_values, 0.0)
        elif shap_values.ndim == 3:
            if shap_values.shape[-1] in (3, 4):
                heatmap = np.mean(np.maximum(shap_values, 0.0), axis=-1)
            elif shap_values.shape[0] in (3, 4):
                heatmap = np.mean(np.maximum(shap_values, 0.0), axis=0)
            else:
                heatmap = np.mean(np.maximum(shap_values, 0.0), axis=0)
        elif shap_values.ndim == 4:
            selected = shap_values[class_idx] if class_idx is not None and class_idx < shap_values.shape[0] else shap_values[0]
            if selected.ndim == 3 and selected.shape[-1] in (3, 4):
                heatmap = np.mean(np.maximum(selected, 0.0), axis=-1)
            else:
                heatmap = np.mean(np.maximum(selected, 0.0), axis=0)
        else:
            non_spatial_axes = tuple(range(shap_values.ndim - 2))
            heatmap = np.mean(
                np.maximum(shap_values, 0.0),
                axis=non_spatial_axes
            )

        # Debug: check variance in heatmap before normalization
        try:
            print(f"SHAP heatmap before norm: min={heatmap.min()}, max={heatmap.max()}")
        except Exception:
            pass

        # Use percentile-based contrast stretching to enhance visibility
        try:
            vmin, vmax = np.percentile(heatmap, (2, 98))
        except Exception:
            vmin, vmax = float(heatmap.min()), float(heatmap.max())

        if vmax - vmin < 1e-8:
            vmin, vmax = float(heatmap.min()), float(heatmap.max())

        heatmap = np.clip((heatmap - vmin) / (vmax - vmin + 1e-8), 0.0, 1.0)

        # Optional gamma correction to emphasize mid/high values (gamma<1 brightens)
        heatmap = np.power(heatmap, 0.6)

        # Amplify heatmap to make hotspots more visible (tunable)
        heatmap = np.clip(heatmap * 3.0, 0.0, 1.0)

        # Debug: check variance after normalization
        try:
            print(f"SHAP heatmap after norm (vmin={vmin}, vmax={vmax}): min={heatmap.min()}, max={heatmap.max()}")
        except Exception:
            pass

        def apply_colormap_name(colormap):
            cmap_rgb = cv2.applyColorMap(
                np.uint8(np.clip(heatmap * 255, 0, 255)),
                colormap
            )
            return cv2.cvtColor(cmap_rgb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        colormaps = {
            'jet': cv2.COLORMAP_JET,
            'hot': cv2.COLORMAP_HOT,
            'inferno': cv2.COLORMAP_INFERNO,
        }

        # Blend heatmap over a grayscale (high-contrast) version of the original image
        try:
            img_uint8 = np.uint8(np.clip(img_np, 0.0, 1.0) * 255)
            gray = cv2.cvtColor(img_uint8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
            gray_rgb = np.stack([gray, gray, gray], axis=-1)
        except Exception:
            gray_rgb = img_np

        if save_path:
            base, ext = os.path.splitext(save_path)
            os.makedirs(os.path.dirname(save_path) or '.', exist_ok=True)
            saved_paths = {}
            for name, cmap in colormaps.items():
                cmap_rgb = apply_colormap_name(cmap)
                fused = np.clip(0.75 * cmap_rgb + 0.25 * gray_rgb, 0, 1)
                fused_path = f"{base}_{name}{ext}"
                Image.fromarray(np.uint8(fused * 255)).save(fused_path, format='PNG')
                saved_paths[name] = fused_path

            # Also save the primary jet output as the requested save_path for compatibility.
            if 'jet' in saved_paths:
                if saved_paths['jet'] != save_path:
                    Image.fromarray(np.uint8(np.clip(0.75 * apply_colormap_name(cv2.COLORMAP_JET) + 0.25 * gray_rgb, 0, 1) * 255)).save(save_path, format='PNG')
            return saved_paths

        cmap_rgb = apply_colormap_name(cv2.COLORMAP_JET)
        fused = np.clip(0.75 * cmap_rgb + 0.25 * gray_rgb, 0, 1)

        fig, ax = plt.subplots(figsize=(6, 6))
        fig.patch.set_facecolor("black")

        ax.imshow(fused)
        ax.set_title(f"SHAP Overlay\n{labels[class_idx]}", color="white")
        ax.axis("off")

        plt.tight_layout()

        return fig