"""
Weather Integration Module
Uses Open-Meteo API (free, no API key required) to fetch real-time weather data
Computes Disease Favorable Index (DFI) for weather-based risk assessment
"""

import requests
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"

# Disease weather risk thresholds
DISEASE_WEATHER_TRIGGERS = {
    "fungal": {"min_temp": 15, "max_temp": 30, "min_humidity": 75, "min_rain": 2},
    "bacterial": {"min_temp": 20, "max_temp": 35, "min_humidity": 70, "min_rain": 5},
    "oomycete": {"min_temp": 10, "max_temp": 22, "min_humidity": 85, "min_rain": 5},
    "viral_vector": {"min_temp": 25, "max_temp": 38, "min_humidity": 40, "max_humidity": 70},
    "mite": {"min_temp": 27, "max_temp": 42, "max_humidity": 60, "high_temp_dry": True},
}

DISEASE_TO_PATHOGEN_TYPE = {
    "Apple scab": "fungal", "Black rot": "fungal", "Cedar apple rust": "fungal",
    "Powdery mildew": "fungal", "Gray leaf spot": "fungal", "Common rust": "fungal",
    "Northern Leaf Blight": "fungal", "Grape Black rot": "fungal", "Esca": "fungal",
    "Leaf blight": "fungal", "Early blight": "fungal", "Leaf scorch": "fungal",
    "Leaf Mold": "fungal", "Septoria leaf spot": "fungal", "Target Spot": "fungal",
    "Late blight": "oomycete",
    "Bacterial spot": "bacterial", "Huanglongbing": "bacterial",
    "Tomato mosaic virus": "viral_vector", "Tomato Yellow Leaf Curl Virus": "viral_vector",
    "Spider mites": "mite",
}


class WeatherIntegration:
    def __init__(self):
        self.cache = {}

    def get_weather(self, lat: float, lon: float) -> dict:
        """
        Fetch current weather and 7-day forecast from Open-Meteo.

        Returns:
            dict with current conditions and forecast
        """
        cache_key = f"{lat:.2f}_{lon:.2f}"
        if cache_key in self.cache:
            return self.cache[cache_key]

        params = {
            "latitude": lat,
            "longitude": lon,
            "current": [
                "temperature_2m", "relative_humidity_2m", "precipitation",
                "weather_code", "wind_speed_10m", "apparent_temperature",
                "cloud_cover", "surface_pressure"
            ],
            "daily": [
                "temperature_2m_max", "temperature_2m_min", "precipitation_sum",
                "relative_humidity_2m_max", "relative_humidity_2m_min",
                "weather_code", "wind_speed_10m_max"
            ],
            "timezone": "auto",
            "forecast_days": 7
        }

        try:
            response = requests.get(OPEN_METEO_URL, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            current = data.get("current", {})
            daily = data.get("daily", {})

            weather_data = {
                "temperature": current.get("temperature_2m", 25),
                "humidity": current.get("relative_humidity_2m", 60),
                "precipitation": current.get("precipitation", 0),
                "wind_speed": current.get("wind_speed_10m", 10),
                "cloud_cover": current.get("cloud_cover", 50),
                "weather_code": current.get("weather_code", 0),
                "description": self._weather_code_to_desc(current.get("weather_code", 0)),
                "forecast": self._build_forecast(daily),
                "lat": lat,
                "lon": lon,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "raw": data
            }

            self.cache[cache_key] = weather_data
            return weather_data

        except Exception as e:
            logger.error(f"Weather fetch failed: {e}")
            return self._default_weather()

    def geocode_city(self, city_name: str) -> tuple[float, float, str]:
        """Convert city name to coordinates."""
        try:
            params = {"name": city_name, "count": 1, "language": "en", "format": "json"}
            response = requests.get(GEOCODING_URL, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()

            if data.get("results"):
                r = data["results"][0]
                return r["latitude"], r["longitude"], r.get("name", city_name)
        except Exception as e:
            logger.error(f"Geocoding failed: {e}")

        # Fallback: New Delhi
        return 28.6139, 77.2090, "New Delhi"

    def compute_disease_risk(self, weather: dict, disease: str) -> dict:
        """
        Compute disease risk index (0-100) based on weather conditions.

        Returns:
            dict with risk_score, risk_level, and contributing_factors
        """
        # Determine pathogen type
        pathogen_type = "fungal"  # default
        for key, ptype in DISEASE_TO_PATHOGEN_TYPE.items():
            if key.lower() in disease.lower():
                pathogen_type = ptype
                break

        thresholds = DISEASE_WEATHER_TRIGGERS.get(pathogen_type, DISEASE_WEATHER_TRIGGERS["fungal"])
        temp = weather.get("temperature", 20)
        humidity = weather.get("humidity", 60)
        rain = weather.get("precipitation", 0)

        risk_score = 0
        factors = []

        # Temperature check
        min_t = thresholds.get("min_temp", 15)
        max_t = thresholds.get("max_temp", 30)
        if min_t <= temp <= max_t:
            temp_score = 30
            risk_score += temp_score
            factors.append(f"Temperature {temp}°C is in optimal disease range ({min_t}-{max_t}°C)")

        # Humidity check
        min_h = thresholds.get("min_humidity", 70)
        if humidity >= min_h:
            h_score = min(35, int((humidity - min_h) / (100 - min_h) * 35))
            risk_score += h_score
            factors.append(f"High humidity ({humidity}%) favors pathogen growth and spread")

        # Rainfall check
        min_r = thresholds.get("min_rain", 2)
        if rain >= min_r:
            r_score = min(25, int(rain * 2.5))
            risk_score += r_score
            factors.append(f"Recent precipitation ({rain}mm) enables spore splash and spread")

        # High temp + dry (mite trigger)
        if thresholds.get("high_temp_dry") and temp > 28 and humidity < 60:
            risk_score = min(95, risk_score + 30)
            factors.append(f"Hot dry conditions ({temp}°C, {humidity}% RH) strongly favor mite outbreaks")

        risk_score = min(100, risk_score)
        risk_level = (
            "Critical" if risk_score >= 80 else
            "High" if risk_score >= 60 else
            "Moderate" if risk_score >= 35 else
            "Low"
        )

        # 7-day trend
        forecast = weather.get("forecast", [])
        future_high_risk_days = sum(
            1 for d in forecast
            if min_t <= d.get("temp_max", 20) <= max_t and d.get("humidity_max", 50) >= min_h
        )

        return {
            "risk_score": risk_score,
            "risk_level": risk_level,
            "pathogen_type": pathogen_type,
            "contributing_factors": factors,
            "forecast_risk_days": future_high_risk_days,
            "risk_color": {"Critical": "#FF0000", "High": "#FF6600", "Moderate": "#FFA500", "Low": "#4CAF50"}.get(risk_level, "#FFA500")
        }

    def _build_forecast(self, daily: dict) -> list[dict]:
        """Build a structured 7-day forecast."""
        forecast = []
        dates = daily.get("time", [])
        for i, date in enumerate(dates[:7]):
            forecast.append({
                "date": date,
                "temp_max": daily.get("temperature_2m_max", [20]*7)[i],
                "temp_min": daily.get("temperature_2m_min", [15]*7)[i],
                "precipitation": daily.get("precipitation_sum", [0]*7)[i],
                "humidity_max": daily.get("relative_humidity_2m_max", [60]*7)[i],
                "humidity_min": daily.get("relative_humidity_2m_min", [40]*7)[i],
                "wind_max": daily.get("wind_speed_10m_max", [10]*7)[i],
                "weather_code": daily.get("weather_code", [0]*7)[i],
                "description": self._weather_code_to_desc(daily.get("weather_code", [0]*7)[i])
            })
        return forecast

    def _weather_code_to_desc(self, code: int) -> str:
        """Convert WMO weather code to human-readable description."""
        codes = {
            0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
            45: "Foggy", 48: "Depositing rime fog", 51: "Light drizzle", 53: "Moderate drizzle",
            55: "Dense drizzle", 61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
            71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow", 80: "Slight showers",
            81: "Moderate showers", 82: "Violent showers", 95: "Thunderstorm",
            96: "Thunderstorm with hail", 99: "Thunderstorm with heavy hail"
        }
        return codes.get(code, "Unknown conditions")

    def _default_weather(self) -> dict:
        """Return default weather data when API fails."""
        return {
            "temperature": 25, "humidity": 65, "precipitation": 0,
            "wind_speed": 10, "cloud_cover": 40, "weather_code": 0,
            "description": "Unable to fetch weather data", "forecast": [],
            "lat": 28.6139, "lon": 77.2090,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "error": "Weather API unavailable"
        }
