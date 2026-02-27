"""
Treatment Advisor Module
Provides structured treatment recommendations, prevention methods,
and chemical/organic treatment suggestions based on detected disease
"""

import logging
from modules.knowledge_base import KnowledgeBase

logger = logging.getLogger(__name__)

SEVERITY_COLORS = {
    "Critical": "#FF0000",
    "High": "#FF6600",
    "Moderate": "#FFA500",
    "Low": "#90EE90",
    "Healthy": "#00FF7F"
}

SEVERITY_ACTIONS = {
    "Critical": "Immediate intervention required! Isolate affected plants and begin emergency treatment.",
    "High": "Urgent treatment needed within 48 hours. Begin chemical management immediately.",
    "Moderate": "Start treatment within this week. Monitor spread closely.",
    "Low": "Monitor situation. Light preventive treatment recommended.",
    "Healthy": "Plant appears healthy. Maintain regular preventive care."
}


class TreatmentAdvisor:
    def __init__(self, knowledge_base: KnowledgeBase):
        self.kb = knowledge_base

    def get_treatment_plan(
        self,
        disease_label: str,
        plant: str,
        disease: str,
        severity: str,
        is_healthy: bool,
        weather_context: dict = None
    ) -> dict:
        """
        Generate a comprehensive treatment plan.

        Returns:
            dict with chemical, organic, prevention, risk_warnings, priority_action
        """
        full_entry = self.kb.get_disease_entry(disease_label)

        if is_healthy:
            return self._healthy_plant_plan(plant)

        if not full_entry:
            return self._default_plan(disease, severity)

        # Build weather-adjusted recommendations
        chemical = full_entry.get("chemical_treatments", [])
        organic = full_entry.get("organic_treatments", [])
        prevention = full_entry.get("prevention", [])
        risk_factors = full_entry.get("risk_factors", [])

        risk_warnings = self._generate_risk_warnings(
            disease, severity, risk_factors, weather_context
        )

        # Priority chemical recommendation based on severity
        priority_chemical = chemical[0] if chemical else "Consult local agronomist"
        priority_organic = organic[0] if organic else "Remove infected tissue immediately"

        return {
            "priority_action": SEVERITY_ACTIONS.get(severity, SEVERITY_ACTIONS["Moderate"]),
            "severity": severity,
            "severity_color": SEVERITY_COLORS.get(severity, "#FFA500"),
            "chemical_treatments": chemical,
            "organic_treatments": organic,
            "prevention_methods": prevention,
            "risk_warnings": risk_warnings,
            "primary_chemical": priority_chemical,
            "primary_organic": priority_organic,
            "spray_frequency": full_entry.get("spray_frequency", "Every 7-10 days"),
            "recovery_time": full_entry.get("recovery_time", "4-6 weeks"),
            "recovery_possibility": self._recovery_chance(disease, severity)
        }

    def _generate_risk_warnings(
        self, disease: str, severity: str, risk_factors: list, weather_context: dict = None
    ) -> list[str]:
        """Generate context-aware risk warnings."""
        warnings = []

        if severity == "Critical":
            warnings.append(f"🚨 CRITICAL: {disease} can cause complete crop loss. Remove heavily infected plants immediately to prevent spread.")

        if severity in ["Critical", "High"]:
            warnings.append("⚠️ HIGH SPREAD RISK: This disease spreads rapidly. Avoid moving tools between sections without sterilization.")

        if weather_context:
            humidity = weather_context.get("humidity", 50)
            temp = weather_context.get("temperature", 20)
            rain = weather_context.get("precipitation", 0)

            if humidity > 80:
                warnings.append(f"🌧️ HIGH HUMIDITY ALERT ({humidity}%): Current conditions strongly favor disease spread. Apply fungicide immediately.")

            if rain > 10:
                warnings.append(f"🌧️ RAINFALL WARNING ({rain:.1f}mm): Rain splashes spores between plants. Apply protective fungicide after rain stops.")

            if 20 <= temp <= 30 and any("warm" in r.lower() for r in risk_factors):
                warnings.append(f"🌡️ TEMPERATURE ALERT ({temp}°C): Current temperature is optimal for pathogen growth.")

        if not warnings:
            warnings.append(f"📋 Monitor plants every 3-5 days for progression of {disease} symptoms.")

        # General season warning
        warnings.append("📅 Maintain spray schedule consistently. Skipping applications allows disease to rebound.")

        return warnings

    def _healthy_plant_plan(self, plant: str) -> dict:
        return {
            "priority_action": "✅ Plant appears healthy! Maintain preventive care routine.",
            "severity": "Healthy",
            "severity_color": SEVERITY_COLORS["Healthy"],
            "chemical_treatments": ["No chemical treatment needed"],
            "organic_treatments": [
                "Neem oil preventive spray every 14 days",
                "Compost application for soil health",
                "Balanced NPK fertilization",
                "Regular crop scouting for early detection"
            ],
            "prevention_methods": [
                f"Scout {plant} plants weekly for early signs of disease",
                "Ensure adequate plant spacing for airflow",
                "Water at base to minimize leaf wetness",
                "Remove weeds that host plant pathogens"
            ],
            "risk_warnings": ["✅ No immediate disease risk detected. Continue monitoring."],
            "primary_chemical": "No treatment required",
            "primary_organic": "Neem oil preventive spray",
            "spray_frequency": "Preventive spray every 14-21 days",
            "recovery_time": "N/A - Plant is healthy",
            "recovery_possibility": "N/A"
        }

    def _default_plan(self, disease: str, severity: str) -> dict:
        return {
            "priority_action": SEVERITY_ACTIONS.get(severity, SEVERITY_ACTIONS["Moderate"]),
            "severity": severity,
            "severity_color": SEVERITY_COLORS.get(severity, "#FFA500"),
            "chemical_treatments": [
                "Copper-based fungicide/bactericide at label rate",
                "Mancozeb 75 WP at 2.5 g/L water",
                "Consult local agricultural extension services"
            ],
            "organic_treatments": [
                "Neem oil spray (5 mL/L) every 7 days",
                "Remove and destroy infected plant parts",
                "Bordeaux mixture application",
                "Improve plant spacing for airflow"
            ],
            "prevention_methods": [
                "Crop rotation with non-host plants",
                "Use certified disease-free planting material",
                "Sterilize tools between plants",
                "Monitor regularly for early detection"
            ],
            "risk_warnings": [f"⚠️ {disease} disease detected. Begin treatment program immediately."],
            "primary_chemical": "Copper-based fungicide at label rate",
            "primary_organic": "Neem oil spray 5 mL/L",
            "spray_frequency": "Every 7-10 days",
            "recovery_time": "4-6 weeks with proper treatment",
            "recovery_possibility": "Good (with early intervention)"
        }

    def _recovery_chance(self, disease: str, severity: str) -> str:
        # Diseases with no cure
        no_cure = ["citrus_greening", "mosaic_virus", "ylcv", "esca"]
        if any(nc in disease.lower() for nc in ["greening", "mosaic", "curl virus", "esca"]):
            return "Poor (no complete cure available)"
        if severity == "Critical":
            return "Fair (with immediate aggressive intervention)"
        if severity == "High":
            return "Good (with prompt treatment)"
        return "Excellent (with proper management)"
