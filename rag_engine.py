"""
RAG Engine + AI Explainer Module
Combines RAG retrieval with Google Gemini for rich AI-generated explanations.
Uses both domain-specific retrieved knowledge + generative AI.

Key design: Gemini is lazy-initialised on each call using the CURRENT
environment variable os.environ["GOOGLE_API_KEY"]. This allows the user to
enter their API key at runtime in the Streamlit sidebar.
"""

import os
import json
import logging
from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


class RAGExplainer:
    def __init__(self, knowledge_base):
        self.kb = knowledge_base
        # Do NOT cache Gemini model here — the API key may not yet be set.

    # ------------------------------------------------------------------
    # Lazy Gemini access — always reads current env key
    # ------------------------------------------------------------------
    def _get_gemini_model(self):
        """
        Return a Gemini GenerativeModel if a valid API key exists
        in os.environ right now.  Returns None otherwise.
        """
        api_key = os.environ.get("GOOGLE_API_KEY", "").strip()
        if not api_key or api_key == "your_google_gemini_api_key_here":
            return None
        try:
            import google.generativeai as genai
            genai.configure(api_key=api_key)
            model = genai.GenerativeModel("gemini-1.5-flash")
            return model
        except Exception as e:
            logger.error(f"Gemini init failed: {e}")
            return None

    # ------------------------------------------------------------------
    # Query generation
    # ------------------------------------------------------------------
    def generate_query(self, disease_label: str, plant: str, disease: str) -> dict[str, str]:
        return {
            "what": f"What is {disease} disease in {plant} plants? Scientific description and classification.",
            "why": f"Why does {disease} occur in {plant}? Causes, conditions, and pathogen lifecycle.",
            "how": f"How does {disease} affect {plant} plants? Symptoms, progression, and yield impact.",
            "treatment": f"Chemical and organic treatment recommendations for {disease} in {plant}",
            "prevention": f"Prevention methods and risk factors for {disease} in {plant} crops",
        }

    def retrieve_context(self, disease_label: str, plant: str, disease: str) -> dict[str, list]:
        queries = self.generate_query(disease_label, plant, disease)
        context = {}
        for aspect, query in queries.items():
            chunks = self.kb.retrieve(query, n_results=3)
            context[aspect] = chunks
        full_entry = self.kb.get_disease_entry(disease_label)
        context["full_entry"] = full_entry
        return context

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------
    def generate_explanation(
        self,
        disease_label: str,
        plant: str,
        disease: str,
        confidence: float,
        weather_context: dict = None
    ) -> dict:
        """
        Generate comprehensive AI explanation using RAG + Gemini.
        Gemini model is obtained lazily so the user-provided API key is always used.
        """
        context = self.retrieve_context(disease_label, plant, disease)
        full_entry = context.get("full_entry")

        # Try Gemini on every call — key may have been set after init
        gemini_model = self._get_gemini_model()

        if gemini_model and full_entry:
            return self._generate_with_gemini(
                gemini_model,
                disease_label, plant, disease, confidence,
                context, full_entry, weather_context
            )
        else:
            if not gemini_model:
                logger.info("No Gemini API key — using template explanation.")
            return self._generate_template(
                disease_label, plant, disease, confidence,
                full_entry, weather_context
            )

    # ------------------------------------------------------------------
    # Gemini-powered generation
    # ------------------------------------------------------------------
    def _generate_with_gemini(
        self, gemini_model, disease_label, plant, disease, confidence,
        context, full_entry, weather_context
    ) -> dict:
        # Build RAG context string
        rag_text = ""
        for aspect, chunks in context.items():
            if aspect == "full_entry":
                continue
            for chunk in chunks:
                if chunk["relevance_score"] > 0.3:
                    rag_text += f"- {chunk['content']}\n"

        weather_note = ""
        if weather_context:
            weather_note = f"""
Current Weather Context:
- Temperature: {weather_context.get('temperature', 'N/A')}°C
- Humidity: {weather_context.get('humidity', 'N/A')}%
- Precipitation: {weather_context.get('precipitation', 'N/A')} mm
- Conditions: {weather_context.get('description', 'N/A')}
"""

        prompt = f"""You are an expert plant pathologist AI assistant. Using the retrieved domain knowledge below, generate a comprehensive plant disease advisory report.

DETECTED DISEASE: {disease} on {plant} (Confidence: {confidence:.1f}%)
{weather_note}

RETRIEVED DOMAIN KNOWLEDGE:
{rag_text}

Generate a structured JSON response with these exact keys:
{{
  "what": "2-3 sentences: What is this disease? Include scientific name, pathogen type, and classification.",
  "why": "2-3 sentences: Why does it occur? Include triggers, environmental conditions, and pathogen lifecycle.",
  "how": "2-3 sentences: How does it affect the plant? Include symptoms progression and yield impact.",
  "severity_assessment": "1 sentence: Current severity level assessment based on the disease and confidence level.",
  "future_risk": "1-2 sentences: Future risk if left untreated.",
  "weather_risk": "1-2 sentences: How current weather conditions influence this disease risk.",
  "immediate_action": "Most critical immediate action to take."
}}

Respond ONLY with valid JSON. Be specific, accurate, and practical. Base your response on the retrieved knowledge."""

        try:
            response = gemini_model.generate_content(prompt)
            text = response.text.strip()
            if "```json" in text:
                text = text.split("```json")[1].split("```")[0].strip()
            elif "```" in text:
                text = text.split("```")[1].split("```")[0].strip()

            result = json.loads(text)
            result["source"] = "gemini_rag"
            logger.info("Gemini + RAG explanation generated successfully.")
            return result
        except Exception as e:
            logger.error(f"Gemini generation failed: {e}")
            return self._generate_template(
                disease_label, plant, disease, confidence, full_entry, weather_context
            )

    # ------------------------------------------------------------------
    # Template fallback
    # ------------------------------------------------------------------
    def _generate_template(
        self, disease_label, plant, disease, confidence, full_entry, weather_context
    ) -> dict:
        if not full_entry:
            return {
                "what": f"{disease} is a plant disease affecting {plant} crops.",
                "why": "Caused by fungal, bacterial, or viral pathogens under favorable environmental conditions.",
                "how": "Affects leaves, stems, and fruit, reducing photosynthesis and overall crop yield.",
                "severity_assessment": f"Detected with {confidence:.1f}% confidence.",
                "future_risk": "Without treatment, the disease may spread to the entire plant.",
                "weather_risk": "Monitor weather conditions for disease-favorable periods.",
                "immediate_action": "Consult local agricultural extension services.",
                "source": "template"
            }

        weather_risk = "Monitor weather conditions closely for disease-favorable periods."
        if weather_context:
            temp = weather_context.get("temperature", 20)
            humidity = weather_context.get("humidity", 60)
            rain = weather_context.get("precipitation", 0)
            risk_factors = full_entry.get("risk_factors", [])

            if humidity > 80 and any("humid" in r.lower() for r in risk_factors):
                weather_risk = f"⚠️ HIGH RISK: Current humidity ({humidity}%) is favorable for disease spread."
            elif rain > 5 and any("rain" in r.lower() or "wet" in r.lower() for r in risk_factors):
                weather_risk = f"⚠️ HIGH RISK: Recent rainfall ({rain}mm) creates ideal conditions for {disease} spread."
            elif temp > 25 and any("warm" in r.lower() or "hot" in r.lower() for r in risk_factors):
                weather_risk = f"Current temperature ({temp}°C) may accelerate disease progression."
            else:
                weather_risk = f"Current conditions (Temp: {temp}°C, Humidity: {humidity}%) pose moderate risk."

        return {
            "what": full_entry.get("description", f"{disease} is a disease affecting {plant}."),
            "why": full_entry.get("causes", "Caused by pathogen under favorable environmental conditions."),
            "how": full_entry.get("effects", "Affects plant tissue reducing photosynthesis and yield."),
            "severity_assessment": f"Detected with {confidence:.1f}% confidence. Severity: {self._get_severity(full_entry.get('disease_id', ''))}",
            "future_risk": f"Recovery time with treatment: {full_entry.get('recovery_time', '4-6 weeks')}. Without treatment, expect progressive spread.",
            "weather_risk": weather_risk,
            "immediate_action": f"Apply {full_entry.get('spray_frequency', 'regular')} spray program. Start with: {full_entry.get('chemical_treatments', ['Copper-based fungicide'])[0] if full_entry.get('chemical_treatments') else 'Consult expert'}",
            "source": "template_rag"
        }

    def _get_severity(self, disease_id: str) -> str:
        from modules.disease_predictor import SEVERITY_MAP
        for key, val in SEVERITY_MAP.items():
            if disease_id in key.lower():
                return val
        return "Moderate"
