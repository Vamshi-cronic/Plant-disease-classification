"""
Organic Treatment Module
Provides detailed organic and biopesticide treatment recommendations
for each plant disease category
"""

ORGANIC_DATABASE = {
    "neem_oil": {
        "name": "Neem Oil Extract",
        "active_ingredient": "Azadirachtin",
        "dose": "5-10 mL/L water + 2 mL/L emulsifier soap",
        "frequency": "Every 7 days",
        "efficacy": "Moderate",
        "diseases": ["fungal", "mite", "bacterial"],
        "how_to_use": "Dilute in warm water. Spray thoroughly on all leaf surfaces including undersides. Apply in early morning or evening.",
        "advantages": ["Safe to beneficial insects (when dry)", "Broad spectrum", "Prevents resistance development", "OMRI listed"],
        "cautions": ["Can cause phytotoxicity if applied in direct sunlight", "May harm beneficial insects when wet", "Needs to be reapplied after rain"],
        "eco_certified": True
    },
    "bordeaux_mixture": {
        "name": "Bordeaux Mixture",
        "active_ingredient": "Copper sulfate + Lime",
        "dose": "1% solution (10g copper sulfate + 10g lime per liter)",
        "frequency": "Every 14-21 days preventively; every 7-10 days curatively",
        "efficacy": "High",
        "diseases": ["fungal", "bacterial", "oomycete"],
        "how_to_use": "Mix copper sulfate in water, separately mix lime in water, then combine. Must be fresh — do not store. Spray all plant surfaces.",
        "advantages": ["Broad spectrum (fungal + bacterial)", "Well-established organic option", "Durable after drying"],
        "cautions": ["Toxic to earthworms with repeated use", "Can stain fruit", "Do not use in hot weather", "Copper accumulation in soil with heavy use"],
        "eco_certified": True
    },
    "potassium_bicarbonate": {
        "name": "Potassium Bicarbonate",
        "active_ingredient": "Potassium bicarbonate (KHCO₃)",
        "dose": "5-10 g/L water + 0.5% vegetable oil",
        "frequency": "Every 7-10 days",
        "efficacy": "Moderate-High (especially for powdery mildew)",
        "diseases": ["fungal"],
        "how_to_use": "Dissolve in water, add oil and soap emulsifier. Spray at first sign of powdery mildew. Best for preventive use.",
        "advantages": ["Highly effective against powdery mildew", "Low toxicity to humans and environment", "Salt stress helps plants"],
        "cautions": ["Less effective against downy mildew and blights", "Can cause salt damage at high rates", "Reapply after rain"],
        "eco_certified": True
    },
    "copper_hydroxide": {
        "name": "Copper Hydroxide (Kocide)",
        "active_ingredient": "Copper hydroxide [Cu(OH)₂]",
        "dose": "2-3 g/L water",
        "frequency": "Every 7-14 days",
        "efficacy": "High",
        "diseases": ["fungal", "bacterial"],
        "how_to_use": "Mix in water and spray thoroughly to all plant surfaces. Most effective as protective spray before infection.",
        "advantages": ["Very effective against bacterial diseases", "Broad spectrum", "Approved for organic use"],
        "cautions": ["Copper toxicity with overuse", "Do not apply to copper-sensitive crops at high rates", "Avoid mixing with acidic products"],
        "eco_certified": True
    },
    "bacillus_subtilis": {
        "name": "Bacillus subtilis (Serenade)",
        "active_ingredient": "Bacillus subtilis strain QST 713",
        "dose": "4-8 mL/L water per label",
        "frequency": "Every 7 days preventively; every 5 days curatively",
        "efficacy": "Moderate (best as preventive)",
        "diseases": ["fungal", "bacterial"],
        "how_to_use": "Mix in water and apply as foliar spray. Best applied preventively before disease onset. Safe to apply up to day of harvest.",
        "advantages": ["Zero pre-harvest interval", "Safe for beneficial insects, wildlife, humans", "Can be tank-mixed with most pesticides", "OMRI certified"],
        "cautions": ["Lower efficacy under severe disease pressure", "UV light reduces viability — apply in evening", "Short shelf life once mixed"],
        "eco_certified": True
    },
    "sulfur_dust": {
        "name": "Elemental Sulfur / Wettable Sulfur",
        "active_ingredient": "Elemental sulfur (S)",
        "dose": "3-5 g/L (wettable) or dust at 10-15 kg/ha",
        "frequency": "Every 10-14 days",
        "efficacy": "High (especially for powdery mildew and rust)",
        "diseases": ["fungal"],
        "how_to_use": "Apply as wet suspension or dust. Most effective against powdery mildew and rust diseases.",
        "advantages": ["Highly effective against powdery mildew", "Also effective against mites at higher rates", "Low cost and widely available"],
        "cautions": ["NEVER apply when temperature exceeds 32°C (phytotoxicity)", "Do not apply within 2 weeks of oil sprays", "Harmful to beneficial predatory mites"],
        "eco_certified": True
    },
    "trichoderma": {
        "name": "Trichoderma harzianum (BioTricho)",
        "active_ingredient": "Trichoderma harzianum / viride spores",
        "dose": "5-10 g/L water or as soil drench at 2.5 kg/ha",
        "frequency": "Soil drench: Monthly; Foliar: Every 14 days",
        "efficacy": "Moderate (best as soil drench for root protection)",
        "diseases": ["fungal", "oomycete"],
        "how_to_use": "Apply as soil drench at planting/transplanting for root disease prevention. Can be used as foliar spray for above-ground disease management.",
        "advantages": ["Improves root health and plant immunity", "Excellent for soil-borne fungal pathogens", "No phytotoxicity risk", "Enhances plant growth"],
        "cautions": ["Avoid mixing with fungicides or copper-based products", "Store in cool dark conditions", "Efficacy varies by soil type and pH"],
        "eco_certified": True
    },
    "insecticidal_soap": {
        "name": "Insecticidal Soap / Potassium Soap",
        "active_ingredient": "Potassium salts of fatty acids",
        "dose": "5 mL/L water",
        "frequency": "Every 5-7 days",
        "efficacy": "High (contact pest control)",
        "diseases": ["mite", "aphid"],
        "how_to_use": "Spray directly on pests. Contact action only — thorough coverage of leaf undersides essential. Apply in morning or evening.",
        "advantages": ["Very effective against soft-bodied pests (mites, aphids, whitefly)", "Very low toxicity", "No residue concerns", "Available to organic growers"],
        "cautions": ["Contact action only — must hit the pest", "Can cause phytotoxicity on sensitive plants at high concentrations", "Not effective after drying"],
        "eco_certified": True
    },
    "milk_spray": {
        "name": "Milk / Skim Milk Spray",
        "active_ingredient": "Lactoferrin, casein, other proteins",
        "dose": "30-40% milk in water (300-400 mL milk per liter)",
        "frequency": "Every 7-10 days",
        "efficacy": "Low-Moderate (especially for powdery mildew)",
        "diseases": ["fungal", "viral"],
        "how_to_use": "Mix milk in water. Apply in morning so milk dries on leaves. Good preventive against powdery mildew. For ToMV: use 100% milk on hands and tools.",
        "advantages": ["Extremely safe — no toxicity", "Effective for powdery mildew prevention", "Dual use: fungicide + virus sanitation", "Zero cost and easily available"],
        "cautions": ["May smell unpleasant", "Can encourage other microbes on leaves", "Not effective for severe disease outbreaks", "Reapply after rain"],
        "eco_certified": True
    }
}

DISEASE_TO_ORGANIC_TREATMENTS = {
    "Apple___Apple_scab": ["bordeaux_mixture", "sulfur_dust", "bacillus_subtilis"],
    "Apple___Black_rot": ["copper_hydroxide", "bordeaux_mixture", "neem_oil"],
    "Apple___Cedar_apple_rust": ["sulfur_dust", "neem_oil", "copper_hydroxide"],
    "Cherry_(including_sour)___Powdery_mildew": ["potassium_bicarbonate", "sulfur_dust", "neem_oil", "milk_spray"],
    "Corn_(maize)___Cercospora_leaf_spot_Gray_leaf_spot": ["copper_hydroxide", "trichoderma", "bacillus_subtilis"],
    "Corn_(maize)___Common_rust": ["sulfur_dust", "neem_oil", "copper_hydroxide"],
    "Corn_(maize)___Northern_Leaf_Blight": ["copper_hydroxide", "trichoderma", "bacillus_subtilis"],
    "Grape___Black_rot": ["bordeaux_mixture", "copper_hydroxide", "potassium_bicarbonate"],
    "Grape___Esca_(Black_Measles)": ["trichoderma", "copper_hydroxide"],
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": ["bordeaux_mixture", "copper_hydroxide", "neem_oil"],
    "Orange___Haunglongbing_(Citrus_greening)": ["neem_oil", "insecticidal_soap"],
    "Peach___Bacterial_spot": ["copper_hydroxide", "bordeaux_mixture"],
    "Pepper,_bell___Bacterial_spot": ["bordeaux_mixture", "copper_hydroxide", "bacillus_subtilis"],
    "Potato___Early_blight": ["copper_hydroxide", "neem_oil", "bacillus_subtilis"],
    "Potato___Late_blight": ["bordeaux_mixture", "copper_hydroxide", "trichoderma"],
    "Squash___Powdery_mildew": ["potassium_bicarbonate", "milk_spray", "neem_oil", "sulfur_dust"],
    "Strawberry___Leaf_scorch": ["copper_hydroxide", "neem_oil", "bacillus_subtilis"],
    "Tomato___Bacterial_spot": ["bordeaux_mixture", "copper_hydroxide", "bacillus_subtilis"],
    "Tomato___Early_blight": ["copper_hydroxide", "neem_oil", "bacillus_subtilis"],
    "Tomato___Late_blight": ["bordeaux_mixture", "copper_hydroxide", "trichoderma"],
    "Tomato___Leaf_Mold": ["copper_hydroxide", "potassium_bicarbonate", "sulfur_dust"],
    "Tomato___Septoria_leaf_spot": ["copper_hydroxide", "bacillus_subtilis", "neem_oil"],
    "Tomato___Spider_mites_Two-spotted_spider_mite": ["insecticidal_soap", "neem_oil"],
    "Tomato___Target_Spot": ["copper_hydroxide", "neem_oil", "bacillus_subtilis"],
    "Tomato___Tomato_mosaic_virus": ["milk_spray"],
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": ["neem_oil", "insecticidal_soap"],
}

DEFAULT_ORGANICS = ["neem_oil", "bordeaux_mixture", "bacillus_subtilis"]


class OrganicTreatmentAdvisor:
    def get_organic_recommendations(self, disease_label: str) -> dict:
        """
        Get organic treatment recommendations for a disease.

        Returns:
            dict with primary and secondary treatments, and general tips
        """
        # Find matching treatment keys
        treatment_keys = DISEASE_TO_ORGANIC_TREATMENTS.get(
            disease_label, DEFAULT_ORGANICS
        )

        # Also fuzzy match
        if not treatment_keys:
            for key in DISEASE_TO_ORGANIC_TREATMENTS:
                if any(part.lower() in disease_label.lower() for part in key.split("___")):
                    treatment_keys = DISEASE_TO_ORGANIC_TREATMENTS[key]
                    break

        if not treatment_keys:
            treatment_keys = DEFAULT_ORGANICS

        treatments = []
        for tk in treatment_keys:
            if tk in ORGANIC_DATABASE:
                treatments.append(ORGANIC_DATABASE[tk])

        return {
            "primary": treatments[0] if treatments else ORGANIC_DATABASE["neem_oil"],
            "secondary": treatments[1:] if len(treatments) > 1 else [],
            "all_treatments": treatments,
            "certification_note": "All recommended treatments are certified organic or approved for organic farming systems.",
            "general_tips": [
                "🌱 Use organic treatments preventively for best results — once disease is severe, efficacy decreases",
                "🔄 Rotate between different organic products to maintain effectiveness",
                "💧 Apply in early morning or evening to minimize beneficial insect exposure",
                "🌧️ Reapply after rainfall — most organic treatments are rain-washable",
                "📊 Organic treatments may require 2-3 applications to see significant results vs. synthetic pesticides",
                "🧪 You can tank-mix most organic treatments unless specified (always do a jar test first)"
            ]
        }

    def get_all_organics(self) -> list[dict]:
        """Return the full organic products database."""
        return list(ORGANIC_DATABASE.values())
