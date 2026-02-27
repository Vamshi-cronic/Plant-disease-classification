"""
Multi-Leaf Detector Module
Uses OpenCV to detect and segment leaf regions in an image.

Key design principle: The disease prediction model (MobileNetV2, PlantVillage)
was trained on ISOLATED LEAF CLOSE-UPS. Any full-scene image (with soil, fruit,
background) must be cropped to the leaf area before prediction.

Pipeline:
  1. Build a wide leaf-color mask (green + yellow + brown + dark spots + pale)
  2. Find contours → extract leaf bounding boxes
  3. Rank candidates by area × "leaf-shape" score
  4. Return best leaf crop + all detected leaves
  5. Full-image fallback ONLY when no green region detected
"""

import cv2
import numpy as np
from PIL import Image
import logging

logger = logging.getLogger(__name__)


class MultiLeafDetector:
    def __init__(self, min_area_fraction: float = 0.01, max_leaves: int = 8):
        """
        Args:
            min_area_fraction: Min leaf area as % of total image (default 1%)
            max_leaves: Max number of leaves to return
        """
        self.min_area_fraction = min_area_fraction
        self.max_leaves = max_leaves

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect_leaves(self, image: Image.Image) -> tuple:
        """
        Detect leaf regions in an image.

        Returns:
            (list[dict], annotated_PIL_Image)
            Each dict: {id, bbox, area, image (cropped PIL), color, is_primary}
            The first entry is always the BEST (largest valid) leaf crop.
        """
        if image.mode != "RGB":
            image = image.convert("RGB")

        img_np = np.array(image)
        h, w = img_np.shape[:2]
        total_area = h * w
        min_area = int(total_area * self.min_area_fraction)

        leaves, annotated = self._detect(img_np, min_area)

        if not leaves:
            logger.warning("No leaf regions detected – using full image.")
            return self._full_image_result(image), image

        annotated_pil = Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB))
        return leaves, annotated_pil

    def get_best_leaf_crop(self, image: Image.Image) -> Image.Image:
        """
        Return the single best leaf crop for primary disease prediction.
        Falls back to the full image when detection fails.
        """
        leaves, _ = self.detect_leaves(image)
        # leaves[0] is always the primary candidate
        return leaves[0]["image"]

    def preprocess_for_model(self, image: Image.Image,
                             target_size: tuple = (224, 224)) -> Image.Image:
        """Resize leaf crop to square for model input (with grey padding)."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        img_copy = image.copy()
        img_copy.thumbnail(target_size, Image.LANCZOS)
        padded = Image.new("RGB", target_size, (114, 114, 114))
        offset = ((target_size[0] - img_copy.width) // 2,
                  (target_size[1] - img_copy.height) // 2)
        padded.paste(img_copy, offset)
        return padded

    def enhance_contrast(self, image: Image.Image) -> Image.Image:
        """CLAHE contrast enhancement for better leaf visibility."""
        img_np = np.array(image.convert("RGB"))
        img_lab = cv2.cvtColor(img_np, cv2.COLOR_RGB2LAB)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        img_lab[:, :, 0] = clahe.apply(img_lab[:, :, 0])
        return Image.fromarray(cv2.cvtColor(img_lab, cv2.COLOR_LAB2RGB))

    # ------------------------------------------------------------------
    # Detection internals
    # ------------------------------------------------------------------
    def _build_leaf_mask(self, img_bgr: np.ndarray) -> np.ndarray:
        """
        Build binary mask that highlights leaf-coloured pixels.
        Covers: healthy green, yellowing, brown necrosis, dark spots, pale mildew.
        Explicitly EXCLUDES typical fruit/soil/background colours.
        """
        hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)

        # ── Green (healthy leaves) H 22–100 ─────────────────────────────
        mask_green = cv2.inRange(hsv,
            np.array([22, 30, 30]),
            np.array([100, 255, 255]))

        # ── Yellow (early blight, chlorosis) H 18–30 ────────────────────
        mask_yellow = cv2.inRange(hsv,
            np.array([18, 50, 60]),
            np.array([32, 255, 240]))

        # ── Brown necrosis (late blight, scorch) H 5–20 ─────────────────
        mask_brown = cv2.inRange(hsv,
            np.array([5, 40, 35]),
            np.array([20, 200, 190]))

        # ── Dark lesions / spots  low-value, any hue ────────────────────
        mask_dark = cv2.inRange(hsv,
            np.array([0, 0, 15]),
            np.array([180, 60, 90]))

        # ── Powdery mildew (white/grey patches) low-sat high-val ────────
        mask_mildew = cv2.inRange(hsv,
            np.array([0, 0, 190]),
            np.array([180, 35, 255]))

        # Combine — green dominates, others add detail
        mask = mask_green | mask_yellow | mask_brown

        # Only add dark/mildew pixels that are ADJACENT to green (avoid soil/fruit)
        kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        green_dilated = cv2.dilate(mask_green, kernel_small, iterations=3)
        mask |= (mask_dark & green_dilated)
        mask |= (mask_mildew & green_dilated)

        # Morphological cleanup: close holes, remove specks
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (18, 18))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=4)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
        mask = cv2.dilate(mask, kernel, iterations=2)

        return mask

    def _leaf_shape_score(self, contour) -> float:
        """
        Heuristic quality score for a contour being a leaf (not soil/fruit).
        Higher = more likely a leaf.
        Penalises very round objects (fruits) and very elongated ones (stems).
        """
        area = cv2.contourArea(contour)
        if area < 1:
            return 0.0
        perimeter = cv2.arcLength(contour, True)
        if perimeter < 1:
            return 0.0
        # Solidity (convexity fill ratio) — leaves are moderately solid
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = area / hull_area if hull_area > 0 else 0

        # Aspect ratio
        _, _, bw, bh = cv2.boundingRect(contour)
        aspect = max(bw, bh) / max(min(bw, bh), 1)

        # Circularity (4π·Area / P²) — leaves ~0.1–0.6, fruits ~0.7–1.0
        circularity = (4 * np.pi * area) / (perimeter ** 2)

        # Penalise very circular blobs (fruits) and very elongated ones (stems)
        shape_ok = (circularity < 0.75) and (aspect < 7)
        score = area * solidity * (1.0 - circularity * 0.5) if shape_ok else 0.0
        return score

    def _detect(self, img_np: np.ndarray, min_area: int) -> tuple:
        img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)
        mask = self._build_leaf_mask(img_bgr)
        h, w = img_np.shape[:2]

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Score and sort contours
        scored = [(cnt, self._leaf_shape_score(cnt)) for cnt in contours]
        scored = [(c, s) for c, s in scored if cv2.contourArea(c) >= min_area and s > 0]
        scored.sort(key=lambda x: x[1], reverse=True)

        COLOR_PALETTE = [
            (0, 230, 118), (0, 180, 216), (255, 140, 0),
            (255, 68, 68), (156, 39, 176), (0, 255, 255),
            (255, 220, 0), (0, 128, 255)
        ]

        leaves = []
        annotated = img_bgr.copy()

        for i, (cnt, score) in enumerate(scored[:self.max_leaves]):
            x, y, bw, bh = cv2.boundingRect(cnt)

            # Proportional padding (5% of shorter side, min 10px)
            pad = max(10, int(min(bw, bh) * 0.08))
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)

            leaf_crop = img_np[y1:y2, x1:x2]
            if leaf_crop.size == 0:
                continue

            leaf_pil = Image.fromarray(leaf_crop)
            color_bgr = COLOR_PALETTE[i % len(COLOR_PALETTE)]
            color_rgb = (color_bgr[2], color_bgr[1], color_bgr[0])

            is_primary = (i == 0)

            # Annotate with thicker border for primary leaf
            thickness = 4 if is_primary else 2
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color_bgr, thickness)
            label = f"{'★ ' if is_primary else ''}Leaf {i+1}"
            cv2.putText(annotated, label,
                        (x1, max(y1 - 10, 22)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8 if is_primary else 0.65,
                        color_bgr,
                        2 if is_primary else 1)
            cv2.drawContours(annotated, [cnt], -1, color_bgr, 1)

            leaves.append({
                "id": i + 1,
                "bbox": (x1, y1, x2, y2),
                "area": cv2.contourArea(cnt),
                "image": leaf_pil,
                "color": color_rgb,
                "is_primary": is_primary,
                "shape_score": round(score),
            })

        return leaves, annotated

    @staticmethod
    def _full_image_result(image: Image.Image) -> list:
        return [{
            "id": 1,
            "bbox": (0, 0, image.width, image.height),
            "area": image.width * image.height,
            "image": image,
            "color": (0, 230, 118),
            "is_primary": True,
            "shape_score": 0,
        }]
