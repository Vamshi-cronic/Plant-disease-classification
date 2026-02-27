"""
Spray Schedule Generator Module
Generates detailed spray schedules based on disease type and weather conditions
"""

from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

SPRAY_PROGRAMS = {
    "fungal_high": {
        "interval_days": 5,
        "sessions_per_day": "Early morning (before 9 AM)",
        "applications": 8
    },
    "fungal_moderate": {
        "interval_days": 7,
        "sessions_per_day": "Early morning or late evening",
        "applications": 6
    },
    "fungal_low": {
        "interval_days": 10,
        "sessions_per_day": "Morning hours",
        "applications": 4
    },
    "bacterial_high": {
        "interval_days": 5,
        "sessions_per_day": "Early morning",
        "applications": 8
    },
    "oomycete_high": {
        "interval_days": 5,
        "sessions_per_day": "Morning (avoid evening to reduce humidity)",
        "applications": 10
    },
    "mite_high": {
        "interval_days": 5,
        "sessions_per_day": "Early morning or dusk",
        "applications": 6
    },
    "healthy": {
        "interval_days": 21,
        "sessions_per_day": "Morning",
        "applications": 2
    }
}

PRODUCT_ROTATION = {
    "fungal": [
        {"week": 1, "product": "Mancozeb 75 WP", "dose": "2.5 g/L", "type": "Contact", "mode": "Multi-site"},
        {"week": 2, "product": "Azoxystrobin (Amistar)", "dose": "1 mL/L", "type": "Systemic", "mode": "QoI"},
        {"week": 3, "product": "Tebuconazole (Folicur)", "dose": "1 mL/L", "type": "Systemic", "mode": "DMI"},
        {"week": 4, "product": "Chlorothalonil", "dose": "2.5 mL/L", "type": "Contact", "mode": "Multi-site"},
        {"week": 5, "product": "Trifloxystrobin + Tebuconazole", "dose": "0.5 mL/L", "type": "Systemic", "mode": "QoI+DMI"},
        {"week": 6, "product": "Mancozeb 75 WP", "dose": "2.5 g/L", "type": "Contact", "mode": "Multi-site"},
    ],
    "bacterial": [
        {"week": 1, "product": "Copper hydroxide (Kocide)", "dose": "2 g/L", "type": "Contact", "mode": "Bactericide"},
        {"week": 2, "product": "Copper + Mancozeb (tank mix)", "dose": "1.5g + 2g per L", "type": "Contact", "mode": "Broad-spectrum"},
        {"week": 3, "product": "Kasugamycin", "dose": "1 g/L", "type": "Systemic", "mode": "Aminoglycoside"},
        {"week": 4, "product": "Fixed copper (Bordeaux mixture)", "dose": "1%", "type": "Contact", "mode": "Bactericide"},
    ],
    "oomycete": [
        {"week": 1, "product": "Metalaxyl + Mancozeb (Ridomil Gold)", "dose": "2.5 g/L", "type": "Systemic", "mode": "Phenylamide"},
        {"week": 2, "product": "Cymoxanil + Mancozeb (Curzate M8)", "dose": "2.5 g/L", "type": "Translaminar", "mode": "Cyanoacetamide"},
        {"week": 3, "product": "Dimethomorph + Mancozeb", "dose": "2.5 g/L", "type": "Systemic", "mode": "Morpholine"},
        {"week": 4, "product": "Copper-based (Bordeaux mixture)", "dose": "1%", "type": "Contact", "mode": "Inorganic"},
        {"week": 5, "product": "Fenamidone + Fosetyl-Al", "dose": "1.5 mL/L", "type": "Systemic", "mode": "Imidazolinone"},
    ],
    "mite": [
        {"week": 1, "product": "Abamectin (Agrimec)", "dose": "1 mL/L", "type": "Systematic", "mode": "Avermectin"},
        {"week": 2, "product": "Spiromesifen (Oberon)", "dose": "0.5 mL/L", "type": "Contact", "mode": "Ketoenol"},
        {"week": 3, "product": "Bifenazate (Acramite)", "dose": "2 mL/L", "type": "Contact", "mode": "Carbazate"},
        {"week": 4, "product": "Hexythiazox (Nissorun)", "dose": "1 mL/L", "type": "Contact", "mode": "Thiazolidinone"},
    ],
    "healthy": [
        {"week": 1, "product": "Neem oil (preventive)", "dose": "5 mL/L", "type": "Organic", "mode": "Bio-pesticide"},
        {"week": 3, "product": "Copper oxychloride (preventive)", "dose": "2.5 g/L", "type": "Contact", "mode": "Inorganic"},
    ]
}

ORGANIC_ALTERNATIVES = {
    "fungal": ["Neem oil (5 mL/L)", "Copper Bordeaux mixture (0.5-1%)", "Potassium bicarbonate (5 g/L)", "Bacillus subtilis (Serenade)"],
    "bacterial": ["Copper Bordeaux mixture (0.5%)", "Copper oxychloride", "Chitosan-based sprays", "Plant extract bactericides"],
    "oomycete": ["Copper hydroxide (Kocide 2000)", "Phosphorous acid / Potassium phosphonate", "Trichoderma-based products"],
    "mite": ["Neem oil (5-10 mL/L)", "Insecticidal soap (5 mL/L)", "Predatory mite release (Phytoseiulus persimilis)", "Diatomaceous earth"],
    "healthy": ["Neem oil preventive (5 mL/L)", "Compost tea spray"]
}

SPRAY_PRECAUTIONS = [
    "🕘 Apply sprays in early morning (6-9 AM) or late evening to minimize phytotoxicity",
    "🌧️ Do not spray within 24 hours of expected rain",
    "🔄 Always rotate chemical classes to prevent resistance development",
    "🧤 Wear full PPE: gloves, mask, goggles, protective clothing when applying pesticides",
    "📏 Calibrate sprayer to ensure proper coverage (leaf undersides critical)",
    "⚗️ Never mix incompatible chemicals — always do a jar test first",
    "🌡️ Do not apply when temperature exceeds 35°C (phytotoxicity risk)",
    "📝 Keep spray records: date, product, dose, area for resistance management",
    "🌱 Maintain buffer zones near water bodies — minimum 10 meters",
    "⏰ Observe pre-harvest intervals (PHI) for each product"
]


class SprayScheduleGenerator:
    def __init__(self):
        pass

    def generate_schedule(
        self,
        disease: str,
        plant: str,
        severity: str,
        pathogen_type: str,
        is_healthy: bool,
        weather_context: dict = None,
        start_date: datetime = None
    ) -> dict:
        """
        Generate a comprehensive spray schedule.

        Returns:
            dict with schedule entries, precautions, organic alternatives
        """
        if start_date is None:
            start_date = datetime.now()

        if is_healthy:
            pathogen_type = "healthy"
            severity = "Low"

        # Determine program key
        prog_key = f"{pathogen_type}_{severity.lower()}" if not is_healthy else "healthy"
        if prog_key not in SPRAY_PROGRAMS:
            prog_key = f"fungal_moderate"

        program = SPRAY_PROGRAMS.get(prog_key, SPRAY_PROGRAMS["fungal_moderate"])
        products = PRODUCT_ROTATION.get(pathogen_type, PRODUCT_ROTATION["fungal"])
        organic_alts = ORGANIC_ALTERNATIVES.get(pathogen_type, ORGANIC_ALTERNATIVES["fungal"])

        # Weather adjustment
        interval = program["interval_days"]
        if weather_context:
            humidity = weather_context.get("humidity", 60)
            rain = weather_context.get("precipitation", 0)
            if humidity > 85 or rain > 10:
                interval = max(3, interval - 2)  # Shorten interval in wet conditions

        # Build schedule
        schedule_entries = []
        current_date = start_date
        product_cycle = products

        for app_num in range(1, program["applications"] + 1):
            product_info = product_cycle[(app_num - 1) % len(product_cycle)]

            # Skip spray days if heavy rain expected
            weather_note = ""
            if weather_context and weather_context.get("forecast"):
                day_offset = (current_date - start_date).days
                for fc in weather_context["forecast"]:
                    if fc["date"] == current_date.strftime("%Y-%m-%d"):
                        if fc.get("precipitation", 0) > 10:
                            weather_note = "⚠️ Rain forecast — apply before rain or delay 24h after"
                        elif fc.get("temp_max", 25) > 35:
                            weather_note = "🌡️ High temp forecast — spray in early morning only"
                        break

            entry = {
                "application_no": app_num,
                "date": current_date.strftime("%Y-%m-%d"),
                "day_name": current_date.strftime("%A"),
                "product": product_info["product"],
                "dose": product_info["dose"],
                "type": product_info["type"],
                "mode_of_action": product_info["mode"],
                "timing": program["sessions_per_day"],
                "weather_note": weather_note,
                "week": product_info["week"],
                "organic_alternative": organic_alts[(app_num - 1) % len(organic_alts)]
            }
            schedule_entries.append(entry)
            current_date += timedelta(days=interval)

        # Weather-adjusted recommendations
        weather_advisory = self._build_weather_advisory(weather_context, pathogen_type)

        return {
            "disease": disease,
            "plant": plant,
            "severity": severity,
            "pathogen_type": pathogen_type,
            "total_applications": program["applications"],
            "spray_interval_days": interval,
            "program_duration_weeks": (program["applications"] * interval) // 7,
            "schedule": schedule_entries,
            "organic_alternatives": organic_alts,
            "precautions": SPRAY_PRECAUTIONS,
            "weather_advisory": weather_advisory,
            "resistance_management": self._resistance_notes(pathogen_type)
        }

    def _build_weather_advisory(self, weather: dict, pathogen_type: str) -> str:
        if not weather:
            return "Apply sprays in early morning. Monitor weather forecasts regularly."

        temp = weather.get("temperature", 25)
        humidity = weather.get("humidity", 60)
        rain = weather.get("precipitation", 0)

        advisory = []
        if rain > 5:
            advisory.append(f"Rain ({rain}mm) detected. Apply protective sprays immediately after rain stops.")
        if humidity > 80:
            advisory.append(f"High humidity ({humidity}%) — shorten spray intervals to every 5 days.")
        if temp > 33:
            advisory.append(f"High temperature ({temp}°C) — spray ONLY before 9 AM to prevent phytotoxicity.")
        if temp < 15 and pathogen_type == "oomycete":
            advisory.append(f"Cool temperature ({temp}°C) with high humidity — peak late blight risk! Spray immediately.")

        return ". ".join(advisory) if advisory else "Current conditions: apply on schedule as planned."

    def _resistance_notes(self, pathogen_type: str) -> list[str]:
        return [
            f"Rotate between different modes of action (see 'Mode' column) to prevent {pathogen_type} resistance",
            "Never apply the same chemical class more than 2 consecutive times",
            "Mix contact + systemic fungicides for better disease control",
            "Document all spray applications to track resistance risk"
        ]
