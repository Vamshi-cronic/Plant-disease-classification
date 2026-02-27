"""
Disease Predictor Module
Uses HuggingFace MobileNetV2 model for plant disease identification
Model: linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification
38 disease classes from PlantVillage dataset
"""

import torch
import numpy as np
from PIL import Image
from transformers import AutoModelForImageClassification
import logging

logger = logging.getLogger(__name__)

MODEL_ID = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"

# All 38 class labels ordered to match model's id2label exactly
# Verified against: linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification
CLASS_LABELS = [
    "Apple___Apple_scab",                                           # 0
    "Apple___Black_rot",                                            # 1
    "Apple___Cedar_apple_rust",                                     # 2
    "Apple___healthy",                                              # 3
    "Blueberry___healthy",                                          # 4
    "Cherry_(including_sour)___Powdery_mildew",                    # 5
    "Cherry_(including_sour)___healthy",                            # 6
    "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot",           # 7
    "Corn_(maize)___Common_rust",                                   # 8
    "Corn_(maize)___Northern_Leaf_Blight",                          # 9
    "Corn_(maize)___healthy",                                       # 10
    "Grape___Black_rot",                                            # 11
    "Grape___Esca_(Black_Measles)",                                 # 12
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",                   # 13
    "Grape___healthy",                                              # 14
    "Orange___Haunglongbing_(Citrus_greening)",                     # 15
    "Peach___Bacterial_spot",                                       # 16
    "Peach___healthy",                                              # 17
    "Pepper,_bell___Bacterial_spot",                                # 18
    "Pepper,_bell___healthy",                                       # 19
    "Potato___Early_blight",                                        # 20
    "Potato___Late_blight",                                         # 21
    "Potato___healthy",                                             # 22
    "Raspberry___healthy",                                          # 23
    "Soybean___healthy",                                            # 24
    "Squash___Powdery_mildew",                                      # 25
    "Strawberry___Leaf_scorch",                                     # 26
    "Strawberry___healthy",                                         # 27
    "Tomato___Bacterial_spot",                                      # 28
    "Tomato___Early_blight",                                        # 29
    "Tomato___Late_blight",                                         # 30
    "Tomato___Leaf_Mold",                                           # 31
    "Tomato___Septoria_leaf_spot",                                  # 32
    "Tomato___Spider_mites_Two-spotted_spider_mite",                # 33
    "Tomato___Target_Spot",                                         # 34
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",                       # 35  ← fixed order
    "Tomato___Tomato_mosaic_virus",                                 # 36  ← fixed order
    "Tomato___healthy",                                             # 37
]

SEVERITY_MAP = {
    "Apple___Apple_scab": "Moderate",
    "Apple___Black_rot": "High",
    "Apple___Cedar_apple_rust": "Moderate",
    "Cherry_(including_sour)___Powdery_mildew": "Moderate",
    "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot": "High",
    "Corn_(maize)___Common_rust": "Moderate",
    "Corn_(maize)___Northern_Leaf_Blight": "High",
    "Grape___Black_rot": "High",
    "Grape___Esca_(Black_Measles)": "Critical",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "Moderate",
    "Orange___Haunglongbing_(Citrus_greening)": "Critical",
    "Peach___Bacterial_spot": "High",
    "Pepper,_bell___Bacterial_spot": "High",
    "Potato___Early_blight": "Moderate",
    "Potato___Late_blight": "High",
    "Squash___Powdery_mildew": "Low",
    "Strawberry___Leaf_scorch": "Moderate",
    "Tomato___Bacterial_spot": "High",
    "Tomato___Early_blight": "Moderate",
    "Tomato___Late_blight": "Critical",
    "Tomato___Leaf_Mold": "Moderate",
    "Tomato___Septoria_leaf_spot": "High",
    "Tomato___Spider_mites_Two-spotted_spider_mite": "Moderate",
    "Tomato___Target_Spot": "Moderate",
    "Tomato___Tomato_mosaic_virus": "High",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Critical",
}


def _get_torchvision_transform():
    """Build a standard MobileNetV2 preprocessing pipeline via torchvision."""
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],  # ImageNet stats
            std=[0.229, 0.224, 0.225]
        ),
    ])


class DiseasePredictor:
    def __init__(self):
        self.model = None
        self.feature_extractor = None
        self.tv_transform = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._load_model()

    def _load_model(self):
        """Load HuggingFace model + torchvision preprocessing (reliable for MobileNetV2)."""
        logger.info(f"Loading model: {MODEL_ID}")

        self.model = AutoModelForImageClassification.from_pretrained(MODEL_ID)
        self.model.to(self.device)
        self.model.eval()

        # Always use torchvision transforms — avoids HuggingFace preprocessor
        # config incompatibilities (shortest_edge vs height/width dict format)
        from torchvision import transforms
        self.tv_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],  # ImageNet statistics
                std=[0.229, 0.224, 0.225]
            ),
        ])
        logger.info("DiseasePredictor ready (using torchvision preprocessing).")

    def _preprocess(self, image: Image.Image) -> dict:
        """Preprocess image using torchvision transforms → model inputs dict."""
        if image.mode != "RGB":
            image = image.convert("RGB")
        tensor = self.tv_transform(image).unsqueeze(0).to(self.device)
        return {"pixel_values": tensor}

    def predict(self, image: Image.Image, top_k: int = 5) -> list:
        """
        Predict plant disease from a PIL Image.
        Returns top-K predictions with label, confidence, plant, disease, severity.
        """
        inputs = self._preprocess(image)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probs = torch.nn.functional.softmax(logits, dim=-1)
            top_probs, top_idxs = torch.topk(probs, min(top_k, probs.shape[-1]))

        results = []
        for prob, idx in zip(top_probs[0], top_idxs[0]):
            raw_idx = idx.item()
            confidence = round(prob.item() * 100, 2)

            # Prefer CLASS_LABELS[idx] which uses Plant___Disease format
            # (guaranteed to parse correctly). Fall back to id2label string.
            if 0 <= raw_idx < len(CLASS_LABELS):
                canonical_label = CLASS_LABELS[raw_idx]
            else:
                canonical_label = self.model.config.id2label.get(raw_idx, f"class_{raw_idx}")

            plant, disease = self._parse_label(canonical_label)
            severity = SEVERITY_MAP.get(canonical_label,
                "Healthy" if "healthy" in canonical_label.lower() else "Moderate")
            is_healthy = "healthy" in canonical_label.lower()

            results.append({
                "label": canonical_label,
                "confidence": confidence,
                "plant": plant,
                "disease": "Healthy" if is_healthy else disease,
                "severity": severity,
                "is_healthy": is_healthy,
                "index": raw_idx
            })

        return results

    def _parse_label(self, label: str) -> tuple:
        """
        Parse a label into (plant_name, disease_name).
        Handles PlantVillage format  "Plant___Disease_name"
        and human-readable format   "Plant with Disease" / "Healthy Plant".
        """
        # ── Format 1: PlantVillage canonical  "Apple___Apple_scab" ─────────────
        if "___" in label:
            parts = label.split("___", 1)
            plant = parts[0].replace("_", " ").replace(",", "").strip()
            disease = parts[1].replace("_", " ").strip()
            # Clean parenthetical suffixes  e.g. "(Black Measles)" → kept as is
            disease = disease.replace("(", "").replace(")", "").strip()
            return plant, disease if disease else "Healthy"

        # ── Format 2: Human-readable  "Grape with Black Rot" / "Healthy Apple" ─
        known_plants = [
            "Apple", "Blueberry", "Cherry", "Corn", "Grape", "Orange",
            "Peach", "Pepper", "Potato", "Raspberry", "Soybean",
            "Squash", "Strawberry", "Tomato"
        ]
        label_clean = label.strip()

        # Healthy pattern
        if "healthy" in label_clean.lower():
            for plant in known_plants:
                if plant.lower() in label_clean.lower():
                    return plant, "Healthy"
            return label_clean, "Healthy"

        # "Plant with Disease" pattern
        for plant in known_plants:
            lc = label_clean.lower()
            if lc.startswith(plant.lower()):
                remainder = label_clean[len(plant):].strip()
                if remainder.lower().startswith("with "):
                    disease = remainder[5:].strip()
                elif remainder:
                    disease = remainder.lstrip("_ ").strip()
                else:
                    disease = label_clean
                return plant, disease or label_clean

        # Fallback: full label as disease, unknown plant
        return "Plant", label_clean

    def get_features_for_heatmap(self, image: Image.Image) -> tuple:
        """
        Get pixel values with gradients enabled for heatmap generation.
        Returns (pixel_values_tensor, model, device).
        """
        inputs = self._preprocess(image)
        # Enable gradients on pixel values
        pv = inputs["pixel_values"]
        pv_grad = pv.clone().detach().requires_grad_(True)
        inputs_with_grad = dict(inputs)
        inputs_with_grad["pixel_values"] = pv_grad
        return pv_grad, self.model, inputs_with_grad
