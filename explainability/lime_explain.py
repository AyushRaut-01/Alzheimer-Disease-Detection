# explainability/lime_explain.py

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from skimage.segmentation.boundaries import mark_boundaries
from lime import lime_image

LABELS = ["CN", "MCI", "AD"]


class LIMEExplainer:

    def __init__(self, model, device):

        self.model = model
        self.device = device

        self.explainer = lime_image.LimeImageExplainer(
            random_state=42
        )

    def _predict_fn(self, images):

        self.model.eval()

        batch = torch.from_numpy(images) \
            .permute(0, 3, 1, 2) \
            .float() \
            .to(self.device)

        with torch.no_grad():

            logits = self.model(batch)

            probs = torch.softmax(
                logits,
                dim=1
            ).cpu().numpy()

        return probs

    def explain(
        self,
        img_np,
        num_samples=500
    ):

        explanation = self.explainer.explain_instance(
            img_np.astype(np.double),
            self._predict_fn,
            top_labels=3,
            hide_color=0,
            num_samples=num_samples
        )

        return explanation

    def make_heatmap(self, explanation, label_idx):

        weights = dict(explanation.local_exp[label_idx])

        segments = explanation.segments

        heatmap = np.zeros_like(
            segments,
            dtype=np.float32
        )

        for seg_id, weight in weights.items():

            heatmap[segments == seg_id] = weight

        return heatmap

    def visualize(
        self,
        img_np,
        explanation,
        label_idx,
        labels=LABELS,
        num_features=10,
        save_path=None
    ):

        heatmap = self.make_heatmap(
            explanation,
            label_idx
        )

        heatmap = np.abs(heatmap)
        heatmap = (heatmap - heatmap.min()) / (heatmap.max() - heatmap.min() + 1e-8)

        colored_heatmap = plt.cm.jet(heatmap)[..., :3]
        blended = 0.5 * colored_heatmap + 0.5 * img_np
        blended = np.clip(blended, 0, 1)

        fig, ax = plt.subplots(figsize=(6, 6))
        fig.patch.set_facecolor("black")

        ax.imshow(blended)
        ax.axis("off")

        ax.text(
            0.02,
            0.04,
            f"LIME Fused\n{labels[label_idx]}",
            color="white",
            fontsize=12,
            fontweight="bold",
            va="bottom",
            ha="left",
            transform=ax.transAxes,
            bbox=dict(facecolor="black", alpha=0.55, pad=6, edgecolor="none")
        )

        plt.tight_layout()

        if save_path:
            Image.fromarray(np.uint8(blended * 255)).save(save_path, format="PNG")
            plt.close(fig)
            return save_path

        return fig