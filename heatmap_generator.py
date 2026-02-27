"""
Disease Heatmap Generator
Creates visual heatmap overlays highlighting disease regions in plant images
Uses gradient-based saliency maps for disease localization
"""

import torch
import numpy as np
import cv2
from PIL import Image
import logging

logger = logging.getLogger(__name__)


class HeatmapGenerator:
    def __init__(self):
        pass

    def generate_gradcam_heatmap(
        self,
        image: Image.Image,
        predictor=None,
        target_class_idx: int = None,
        # Legacy params kept for backward compat (ignored)
        model=None,
        feature_extractor=None,
        device: str = "cpu"
    ) -> Image.Image:
        """
        Generate a Grad-CAM style heatmap using gradient saliency.

        Args:
            image: PIL Image (original leaf)
            predictor: DiseasePredictor instance (preferred)
            target_class_idx: Class index to explain (None = top predicted)

        Returns:
            PIL Image with heatmap overlay
        """
        if image.mode != "RGB":
            image = image.convert("RGB")

        img_np = np.array(image)
        original_size = (image.width, image.height)

        try:
            if predictor is None:
                raise ValueError("No predictor provided")

            # Use predictor's preprocessing (handles all fallbacks)
            pv_grad, mdl, inputs = predictor.get_features_for_heatmap(image)

            mdl.eval()
            outputs = mdl(**inputs)
            logits = outputs.logits

            if target_class_idx is None:
                target_class_idx = logits.argmax(dim=-1).item()

            score = logits[0, target_class_idx]
            mdl.zero_grad()
            score.backward()

            gradients = pv_grad.grad
            if gradients is None:
                raise ValueError("No gradients computed")

            # Aggregate across channels
            saliency = gradients.abs().squeeze()
            if saliency.dim() == 3:
                saliency = saliency.max(dim=0)[0]
            saliency = saliency.cpu().detach().numpy()

            # Normalize
            saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min() + 1e-8)
            saliency_resized = cv2.resize(saliency, original_size, interpolation=cv2.INTER_CUBIC)
            saliency_resized = cv2.GaussianBlur(saliency_resized, (21, 21), 0)
            saliency_resized = (saliency_resized - saliency_resized.min()) / (
                saliency_resized.max() - saliency_resized.min() + 1e-8
            )

            return self._create_overlay(img_np, saliency_resized)

        except Exception as e:
            logger.warning(f"Grad-CAM failed ({e}), using intensity heatmap fallback.")
            return self.generate_intensity_heatmap(image)

    def generate_intensity_heatmap(self, image: Image.Image) -> Image.Image:
        """
        Fallback: Generates heatmap based on color analysis
        Highlights brown/yellow disease regions vs green healthy areas
        """
        if image.mode != "RGB":
            image = image.convert("RGB")

        img_np = np.array(image)
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        # Diseased region: yellow-brown (hue 10-40)
        lower_disease = np.array([8, 40, 40])
        upper_disease = np.array([45, 255, 255])
        disease_mask = cv2.inRange(hsv, lower_disease, upper_disease).astype(np.float32) / 255.0

        # Dark necrotic spots
        lower_dark = np.array([0, 0, 0])
        upper_dark = np.array([180, 255, 80])
        dark_mask = cv2.inRange(hsv, lower_dark, upper_dark).astype(np.float32) / 255.0

        # Combine
        combined = np.clip(disease_mask * 0.7 + dark_mask * 0.3, 0, 1)
        combined = cv2.GaussianBlur(combined, (31, 31), 0)

        # Normalize
        if combined.max() > 0:
            combined = combined / combined.max()

        return self._create_overlay(img_np, combined)

    def _create_overlay(self, img_np: np.ndarray, saliency: np.ndarray) -> Image.Image:
        """Create a colored heatmap overlay on the original image."""
        # Convert saliency to colormap
        saliency_uint8 = (saliency * 255).astype(np.uint8)
        heatmap_bgr = cv2.applyColorMap(saliency_uint8, cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        # Ensure same shape
        if heatmap_rgb.shape[:2] != img_np.shape[:2]:
            heatmap_rgb = cv2.resize(heatmap_rgb, (img_np.shape[1], img_np.shape[0]))

        # Blend
        alpha = 0.45
        overlay = cv2.addWeighted(img_np.astype(np.uint8), 1 - alpha, heatmap_rgb, alpha, 0)

        # Add colormap legend bar
        overlay = self._add_legend(overlay)

        return Image.fromarray(overlay)

    def _add_legend(self, img: np.ndarray) -> np.ndarray:
        """Add a colormap legend bar to the bottom of the image."""
        h, w = img.shape[:2]
        bar_h = max(20, h // 20)
        legend_bar = np.linspace(0, 255, w, dtype=np.uint8).reshape(1, -1)
        legend_bar = np.repeat(legend_bar, bar_h, axis=0)
        legend_colored = cv2.applyColorMap(legend_bar, cv2.COLORMAP_JET)
        legend_colored = cv2.cvtColor(legend_colored, cv2.COLOR_BGR2RGB)

        # Add text labels
        cv2.putText(legend_colored, "Healthy", (5, bar_h - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        cv2.putText(legend_colored, "Diseased", (w - 65, bar_h - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

        return np.vstack([img, legend_colored])

    def generate_multi_leaf_heatmap(
        self,
        image: Image.Image,
        leaf_results: list[dict]
    ) -> Image.Image:
        """
        Generate a composite heatmap for multiple detected leaves,
        color-coded by disease severity.
        """
        if image.mode != "RGB":
            image = image.convert("RGB")

        img_np = np.array(image)
        overlay = img_np.copy()

        severity_colors = {
            "Critical": (255, 0, 0),
            "High": (255, 100, 0),
            "Moderate": (255, 200, 0),
            "Low": (100, 200, 0),
            "Healthy": (0, 200, 100),
        }

        for leaf in leaf_results:
            x1, y1, x2, y2 = leaf["bbox"]
            severity = leaf.get("severity", "Moderate")
            is_healthy = leaf.get("is_healthy", False)
            if is_healthy:
                severity = "Healthy"

            color = severity_colors.get(severity, (200, 200, 200))
            alpha = 0.3
            roi = overlay[y1:y2, x1:x2]
            colored = np.full_like(roi, color[::-1])  # BGR
            blend = cv2.addWeighted(roi, 1 - alpha, colored, alpha, 0)
            overlay[y1:y2, x1:x2] = blend

            # Draw border
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color[::-1], 3)

            # Label
            label_text = f"L{leaf['id']}: {severity}"
            cv2.putText(overlay, label_text, (x1 + 4, y1 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color[::-1], 2)

        return Image.fromarray(overlay)
