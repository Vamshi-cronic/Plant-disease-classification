"""
🌿 Plant Disease Classification System
Premium Streamlit Web Application
Multi-Leaf Detection | Vision AI | RAG + Gemini AI | Weather | Spray Schedule | Heatmap
"""

import streamlit as st
import os
import sys
import io
import json
import time
import base64
import logging
import numpy as np
import pandas as pd
from PIL import Image
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ------------------------------------------------------------------
# Page Config — MUST be first Streamlit call
# ------------------------------------------------------------------
st.set_page_config(
    page_title="PlantGuard AI | Disease Classification",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------------------------------------------
# Custom CSS — Premium Dark Theme
# ------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Outfit:wght@400;600;700&display=swap');

:root {
  --bg-primary: #0a0f1e;
  --bg-secondary: #0f1628;
  --bg-card: #131d32;
  --bg-card-hover: #1a2540;
  --accent-green: #00e676;
  --accent-blue: #00b4d8;
  --accent-orange: #ff8c00;
  --accent-red: #ff4444;
  --accent-purple: #9c27b0;
  --text-primary: #f0f4ff;
  --text-secondary: #8899bb;
  --border: rgba(255,255,255,0.08);
  --glass: rgba(255,255,255,0.04);
}

.stApp {
    background: linear-gradient(135deg, #050d1f 0%, #0a1628 50%, #0d1f35 100%);
    font-family: 'Inter', sans-serif;
    color: var(--text-primary);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #070d1a 0%, #0a1422 100%);
    border-right: 1px solid var(--border);
}

/* Header */
.main-header {
    text-align: center;
    padding: 2rem 1rem 1.5rem;
    margin-bottom: 1.5rem;
}
.main-header h1 {
    font-family: 'Outfit', sans-serif;
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #00e676, #00b4d8, #9c27b0);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    letter-spacing: -1px;
}
.main-header p {
    font-size: 1.1rem;
    color: var(--text-secondary);
    margin-top: 0.5rem;
}

/* Cards */
.card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    margin: 0.5rem 0;
    backdrop-filter: blur(20px);
    transition: all 0.3s ease;
}
.card:hover {
    border-color: rgba(0,230,118,0.3);
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(0,230,118,0.1);
}

/* Metric cards */
.metric-card {
    background: linear-gradient(135deg, var(--bg-card), var(--bg-card-hover));
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.2rem;
    text-align: center;
}
.metric-value {
    font-size: 2rem;
    font-weight: 800;
    color: var(--accent-green);
}
.metric-label {
    font-size: 0.8rem;
    color: var(--text-secondary);
    text-transform: uppercase;
    letter-spacing: 1px;
}

/* Disease result badge */
.disease-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.5rem;
    padding: 0.5rem 1.2rem;
    border-radius: 50px;
    font-weight: 600;
    font-size: 0.85rem;
    border: 1px solid;
}
.badge-critical { background: rgba(255,68,68,0.15); border-color: #ff4444; color: #ff4444; }
.badge-high { background: rgba(255,140,0,0.15); border-color: #ff8c00; color: #ff8c00; }
.badge-moderate { background: rgba(255,193,7,0.15); border-color: #ffc107; color: #ffc107; }
.badge-low { background: rgba(76,175,80,0.15); border-color: #4caf50; color: #4caf50; }
.badge-healthy { background: rgba(0,230,118,0.15); border-color: #00e676; color: #00e676; }

/* Section headers */
.section-header {
    font-family: 'Outfit', sans-serif;
    font-size: 1.3rem;
    font-weight: 700;
    color: var(--accent-green);
    border-bottom: 2px solid rgba(0,230,118,0.3);
    padding-bottom: 0.5rem;
    margin: 1.5rem 0 1rem;
}

/* Info boxes */
.info-box {
    background: rgba(0,180,216,0.08);
    border: 1px solid rgba(0,180,216,0.3);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 0.75rem 0;
}
.warning-box {
    background: rgba(255,140,0,0.08);
    border: 1px solid rgba(255,140,0,0.3);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 0.75rem 0;
}
.success-box {
    background: rgba(0,230,118,0.08);
    border: 1px solid rgba(0,230,118,0.3);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 0.75rem 0;
}
.danger-box {
    background: rgba(255,68,68,0.08);
    border: 1px solid rgba(255,68,68,0.3);
    border-radius: 12px;
    padding: 1rem 1.2rem;
    margin: 0.75rem 0;
}

/* Treatment pills */
.treatment-pill {
    display: inline-block;
    padding: 0.3rem 0.9rem;
    background: rgba(0,180,216,0.15);
    border: 1px solid rgba(0,180,216,0.4);
    border-radius: 20px;
    font-size: 0.8rem;
    margin: 0.2rem;
    color: #00b4d8;
}
.organic-pill {
    display: inline-block;
    padding: 0.3rem 0.9rem;
    background: rgba(0,230,118,0.15);
    border: 1px solid rgba(0,230,118,0.4);
    border-radius: 20px;
    font-size: 0.8rem;
    margin: 0.2rem;
    color: #00e676;
}

/* Spray schedule table */
.spray-table { width: 100%; border-collapse: collapse; }
.spray-table th {
    background: rgba(0,230,118,0.15);
    padding: 0.7rem;
    text-align: left;
    font-size: 0.8rem;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    color: var(--accent-green);
    border-bottom: 2px solid rgba(0,230,118,0.3);
}
.spray-table td {
    padding: 0.6rem 0.7rem;
    border-bottom: 1px solid var(--border);
    font-size: 0.85rem;
}
.spray-table tr:hover td { background: var(--glass); }

/* Confidence bar */
.conf-bar-container { margin: 0.4rem 0; }
.conf-bar-label {
    display: flex;
    justify-content: space-between;
    font-size: 0.8rem;
    margin-bottom: 3px;
}
.conf-bar {
    height: 6px;
    border-radius: 3px;
    background: rgba(255,255,255,0.1);
    overflow: hidden;
}
.conf-bar-fill {
    height: 100%;
    border-radius: 3px;
    transition: width 1s ease;
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-card);
    border-radius: 12px;
    padding: 0.3rem;
    border: 1px solid var(--border);
}
.stTabs [data-baseweb="tab"] {
    color: var(--text-secondary);
    border-radius: 8px;
    font-weight: 500;
    font-size: 0.9rem;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, rgba(0,230,118,0.2), rgba(0,180,216,0.2)) !important;
    color: var(--text-primary) !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    border: 2px dashed rgba(0,230,118,0.3);
    border-radius: 16px;
    padding: 1rem;
    background: rgba(0,230,118,0.03);
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #00e676, #00b4d8);
    color: #050d1f;
    font-weight: 700;
    border: none;
    border-radius: 12px;
    padding: 0.7rem 2rem;
    font-size: 1rem;
    transition: all 0.3s ease;
    width: 100%;
}
.stButton > button:hover {
    box-shadow: 0 8px 25px rgba(0,230,118,0.4);
    transform: translateY(-2px);
}

/* Weather card */
.weather-card {
    background: linear-gradient(135deg, rgba(0,180,216,0.1), rgba(0,230,118,0.05));
    border: 1px solid rgba(0,180,216,0.3);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
}
.weather-metric-val {
    font-size: 2.5rem;
    font-weight: 800;
    color: var(--accent-blue);
}
.weather-metric-unit {
    font-size: 1rem;
    color: var(--text-secondary);
}

/* Scrollbar */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-primary); }
::-webkit-scrollbar-thumb { background: rgba(0,230,118,0.3); border-radius: 3px; }

/* Risk gauge */
.risk-gauge {
    text-align: center;
    padding: 1.5rem;
}
.risk-score {
    font-size: 4rem;
    font-weight: 900;
    line-height: 1;
}
.risk-label {
    font-size: 1.2rem;
    font-weight: 600;
    margin-top: 0.5rem;
}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Logger
# ------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Session State Initialization
# ------------------------------------------------------------------
def init_session_state():
    defaults = {
        "predictor": None, "knowledge_base": None, "rag_explainer": None,
        "treatment_advisor": None, "organic_advisor": None,
        "weather_integration": None, "spray_generator": None,
        "heatmap_generator": None, "leaf_detector": None,
        "models_loaded": False,
        "last_results": None, "weather_data": None,
        "city_lat": float(os.getenv("DEFAULT_LATITUDE", 28.6139)),
        "city_lon": float(os.getenv("DEFAULT_LONGITUDE", 77.2090)),
        "city_name": os.getenv("DEFAULT_CITY", "New Delhi"),
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_session_state()

# ------------------------------------------------------------------
# Model Loading
# ------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_all_models():
    """Load all AI models and modules (cached)."""
    sys.path.insert(0, str(Path(__file__).parent))

    from modules.disease_predictor import DiseasePredictor
    from modules.multi_leaf_detector import MultiLeafDetector
    from modules.heatmap_generator import HeatmapGenerator
    from modules.knowledge_base import KnowledgeBase
    from modules.rag_engine import RAGExplainer
    from modules.treatment_advisor import TreatmentAdvisor
    from modules.organic_treatment import OrganicTreatmentAdvisor
    from modules.weather_integration import WeatherIntegration
    from modules.spray_schedule import SprayScheduleGenerator

    predictor = DiseasePredictor()
    kb = KnowledgeBase()

    return {
        "predictor": predictor,
        "leaf_detector": MultiLeafDetector(),
        "heatmap_generator": HeatmapGenerator(),
        "knowledge_base": kb,
        "rag_explainer": RAGExplainer(kb),
        "treatment_advisor": TreatmentAdvisor(kb),
        "organic_advisor": OrganicTreatmentAdvisor(),
        "weather_integration": WeatherIntegration(),
        "spray_generator": SprayScheduleGenerator(),
    }

# ------------------------------------------------------------------
# Sidebar
# ------------------------------------------------------------------
def render_sidebar():
    with st.sidebar:
        st.markdown("""
        <div style='text-align:center; padding: 1rem 0 1.5rem;'>
            <div style='font-size: 3rem;'>🌿</div>
            <div style='font-family: Outfit; font-size: 1.4rem; font-weight: 800;
                background: linear-gradient(135deg, #00e676, #00b4d8);
                -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>
                PlantGuard AI
            </div>
            <div style='font-size: 0.75rem; color: #8899bb; margin-top: 0.3rem;'>
                Smart Disease Advisory System
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # API Key input
        st.markdown("**🔑 Gemini AI Key**")
        api_key_input = st.text_input(
            "Google API Key",
            type="password",
            value=os.getenv("GOOGLE_API_KEY", ""),
            placeholder="Enter your Gemini API key...",
            help="Get a free key at https://makersuite.google.com/app/apikey",
            label_visibility="collapsed"
        )
        if api_key_input:
            os.environ["GOOGLE_API_KEY"] = api_key_input
            st.markdown(
                "<span style='color:#00e676; font-size:0.8rem'>✅ Gemini API key set</span>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                "<span style='color:#ff5252; font-size:0.8rem'>⚠️ No API key — using template explanations</span>",
                unsafe_allow_html=True
            )

        st.markdown("---")

        # Weather location
        st.markdown("**📍 Weather Location**")
        city_input = st.text_input(
            "City Name",
            value=st.session_state.city_name,
            placeholder="e.g. Mumbai, Hyderabad...",
            label_visibility="collapsed"
        )

        if st.button("🔍 Update Location", use_container_width=True):
            if city_input and city_input.strip():
                try:
                    models = load_all_models()
                    lat, lon, name = models["weather_integration"].geocode_city(city_input.strip())
                    st.session_state.city_lat = lat
                    st.session_state.city_lon = lon
                    st.session_state.city_name = name
                    st.session_state.weather_data = None  # Force weather refresh
                    st.success(f"📍 Updated to {name} ({lat:.2f}°N, {lon:.2f}°E)")
                    st.rerun()
                except Exception as e:
                    st.error(f"❌ Could not find '{city_input}'. Try a different spelling.")
            else:
                st.warning("Please enter a city name.")

        st.markdown(f"""
        <div style='text-align:center; font-size: 0.75rem; color: #8899bb; margin-top: 0.5rem;'>
            📍 {st.session_state.city_name}<br>
            {st.session_state.city_lat:.2f}°N, {st.session_state.city_lon:.2f}°E
        </div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        # Model info
        st.markdown("""
        <div class='card' style='font-size: 0.75rem;'>
            <b style='color: #00e676;'>🤖 AI Models</b><br><br>
            🔬 MobileNetV2 Vision AI<br>
            📚 ChromaDB RAG Engine<br>
            💡 Google Gemini Flash<br>
            🌤️ Open-Meteo Weather<br>
            🔍 OpenCV Leaf Detection
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style='text-align:center; font-size: 0.7rem; color: #8899bb; margin-top: 1rem;'>
            38 Disease Classes<br>
            PlantVillage Dataset | v1.0
        </div>
        """, unsafe_allow_html=True)

# ------------------------------------------------------------------
# Helper: Confidence Bar Chart (Plotly)
# ------------------------------------------------------------------
def render_confidence_chart(predictions: list):
    import plotly.graph_objects as go

    labels = [f"{p['plant']} - {p['disease'][:25]}" for p in predictions]
    values = [p["confidence"] for p in predictions]
    colors_list = ["#00e676" if p["is_healthy"] else
                   "#ff4444" if p["confidence"] > 70 else
                   "#ff8c00" if p["confidence"] > 40 else "#ffc107"
                   for p in predictions]

    fig = go.Figure(go.Bar(
        x=values,
        y=labels,
        orientation="h",
        marker=dict(
            color=colors_list,
            opacity=0.85,
            line=dict(color="rgba(255,255,255,0.2)", width=1)
        ),
        text=[f"{v:.1f}%" for v in values],
        textposition="outside",
        textfont=dict(color="#f0f4ff", size=11)
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=0, r=60, t=10, b=10),
        height=max(160, len(predictions) * 55),
        xaxis=dict(
            range=[0, 115],
            showgrid=True,
            gridcolor="rgba(255,255,255,0.07)",
            ticksuffix="%",
            color="#8899bb",
            title=""
        ),
        yaxis=dict(
            color="#f0f4ff",
            tickfont=dict(size=11),
            title=""
        ),
        showlegend=False,
        font=dict(family="Inter")
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ------------------------------------------------------------------
# Helper: Weather Forecast Chart
# ------------------------------------------------------------------
def render_weather_forecast(forecast: list):
    if not forecast:
        return
    import plotly.graph_objects as go

    dates = [f["date"][5:] for f in forecast]  # MM-DD
    temps_max = [f.get("temp_max", 0) for f in forecast]
    temps_min = [f.get("temp_min", 0) for f in forecast]
    rain = [f.get("precipitation", 0) for f in forecast]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=dates, y=temps_max, name="Max Temp",
        line=dict(color="#ff6b35", width=2), mode="lines+markers",
        marker=dict(size=6)
    ))
    fig.add_trace(go.Scatter(
        x=dates, y=temps_min, name="Min Temp",
        line=dict(color="#00b4d8", width=2), mode="lines+markers",
        marker=dict(size=6)
    ))
    fig.add_trace(go.Bar(
        x=dates, y=rain, name="Rainfall (mm)",
        marker_color="rgba(0,180,216,0.3)",
        yaxis="y2"
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color="#f0f4ff", size=11)),
        margin=dict(l=0, r=60, t=10, b=10),
        height=240,
        yaxis=dict(title="Temp (°C)", color="#8899bb", gridcolor="rgba(255,255,255,0.07)"),
        yaxis2=dict(title="Rain (mm)", color="#00b4d8", overlaying="y", side="right"),
        xaxis=dict(color="#8899bb", gridcolor="rgba(255,255,255,0.07)"),
        font=dict(family="Inter")
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

# ------------------------------------------------------------------
# Tab 1: Analysis Results
# ------------------------------------------------------------------
def render_analysis_tab(results: dict, models: dict):
    predictions = results["predictions"]
    top = predictions[0]
    leaf_results = results["leaf_results"]
    explanation = results.get("explanation", {})
    is_multi = len(leaf_results) > 1
    used_full = results.get("used_full_image", False)

    # Show info banner: what was analysed
    if used_full:
        st.info("⚠️ **No distinct leaf region detected** — predicting on the full image. "
                "For best results, upload a close-up photo of a single leaf on a plain background.")
    else:
        primary_leaf = leaf_results[0] if leaf_results else None
        if primary_leaf and not is_multi:
            st.success("🍃 **Leaf region detected** — prediction made on the isolated leaf crop.")
        elif is_multi:
            st.success(f"🍃 **{len(leaf_results)} leaf regions detected** — primary prediction from the largest/best-scored leaf.")

    # Top disease result
    severity = top["severity"]
    is_healthy = top["is_healthy"]
    badge_class = (
        "badge-healthy" if is_healthy else
        f"badge-{severity.lower()}"
    )

    col1, col2, col3 = st.columns([1, 1, 1])
    with col1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value' style='font-size:1.2rem; color: {"#00e676" if is_healthy else "#ff8c00"};'>
                {"✅ Healthy" if is_healthy else "🔬 " + top["disease"]}
            </div>
            <div class='metric-label' style='margin-top:0.3rem;'>Detected Condition</div>
            <div style='margin-top:0.5rem;'>
                <span class='disease-badge {badge_class}'>{severity}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{top["confidence"]:.1f}%</div>
            <div class='metric-label'>AI Confidence</div>
            <div style='margin-top:0.5rem; font-size:0.85rem; color:#8899bb;'>🌱 {top["plant"]}</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        total_leaves = len(leaf_results)
        diseased_leaves = sum(1 for l in leaf_results if not l.get("is_healthy", True))
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value' style='color:#00b4d8;'>{total_leaves}</div>
            <div class='metric-label'>Leaves Detected</div>
            <div style='margin-top:0.5rem; font-size:0.85rem; color:#ff8c00;'>
                {"🚨 " + str(diseased_leaves) + " diseased" if diseased_leaves > 0 else "✅ All healthy"}
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='section-header'>📊 Prediction Confidence</div>", unsafe_allow_html=True)
    render_confidence_chart(predictions)

    # Multi-leaf results
    if is_multi:
        st.markdown("<div class='section-header'>🍃 Multi-Leaf Analysis</div>", unsafe_allow_html=True)
        leaf_cols = st.columns(min(len(leaf_results), 4))
        for i, leaf in enumerate(leaf_results):
            with leaf_cols[i % len(leaf_cols)]:
                leaf_pred = leaf.get("prediction")
                if leaf_pred and leaf["image"]:
                    st.image(leaf["image"], caption=f'Leaf {leaf["id"]}', use_container_width=True)
                    sev = leaf_pred.get("severity", "Moderate")
                    is_h = leaf_pred.get("is_healthy", False)
                    badge = "badge-healthy" if is_h else f"badge-{sev.lower()}"
                    st.markdown(f"""
                    <div style='text-align:center; margin-top:-0.5rem;'>
                        <span class='disease-badge {badge}' style='font-size:0.7rem;'>
                            {"✅ Healthy" if is_h else leaf_pred.get("disease","Unknown")[:20]}
                        </span><br>
                        <span style='font-size:0.7rem; color:#8899bb;'>{leaf_pred.get("confidence",0):.1f}% confidence</span>
                    </div>
                    """, unsafe_allow_html=True)

    # AI Explanation
    if explanation:
        st.markdown("<div class='section-header'>🧠 AI Disease Analysis</div>", unsafe_allow_html=True)
        source_badge = "🤖 Gemini + RAG" if explanation.get("source") == "gemini_rag" else "📚 RAG Knowledge Base"
        st.markdown(f"<div style='font-size:0.75rem; color:#8899bb; margin-bottom:0.5rem;'>{source_badge}</div>",
                    unsafe_allow_html=True)

        exp_col1, exp_col2 = st.columns(2)
        with exp_col1:
            st.markdown(f"""
            <div class='info-box'>
                <b style='color:#00b4d8;'>🔬 What is this disease?</b><br>
                <span style='font-size:0.9rem;'>{explanation.get("what", "Analysis in progress...")}</span>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class='info-box'>
                <b style='color:#9c27b0;'>❓ Why does it occur?</b><br>
                <span style='font-size:0.9rem;'>{explanation.get("why", "Analyzing causes...")}</span>
            </div>
            """, unsafe_allow_html=True)

        with exp_col2:
            st.markdown(f"""
            <div class='info-box'>
                <b style='color:#ff8c00;'>💢 How does it affect the plant?</b><br>
                <span style='font-size:0.9rem;'>{explanation.get("how", "Evaluating effects...")}</span>
            </div>
            """, unsafe_allow_html=True)

            future_risk = explanation.get("future_risk", "")
            if future_risk:
                st.markdown(f"""
                <div class='warning-box'>
                    <b style='color:#ff8c00;'>⚠️ Future Risk</b><br>
                    <span style='font-size:0.9rem;'>{future_risk}</span>
                </div>
                """, unsafe_allow_html=True)

        if explanation.get("immediate_action"):
            st.markdown(f"""
            <div class='danger-box'>
                <b style='color:#ff4444;'>🚨 Immediate Action Required:</b><br>
                <span style='font-size:0.9rem;'>{explanation.get("immediate_action")}</span>
            </div>
            """, unsafe_allow_html=True)

# ------------------------------------------------------------------
# Tab 2: Treatment Recommendations
# ------------------------------------------------------------------
def render_treatment_tab(results: dict):
    treatment = results.get("treatment", {})
    organic_recs = results.get("organic_recs", {})

    if not treatment:
        st.info("Run analysis first to see treatment recommendations.")
        return

    # Priority action
    action_color = treatment.get("severity_color", "#FFA500")
    st.markdown(f"""
    <div class='card' style='border-color: {action_color}66; background: linear-gradient(135deg, {action_color}11, {action_color}05);'>
        <div style='font-size:1.1rem; font-weight:700; color:{action_color};'>
            {treatment.get("priority_action", "Begin treatment protocol")}
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("<div class='section-header'>💊 Chemical Treatments</div>", unsafe_allow_html=True)
        for i, t in enumerate(treatment.get("chemical_treatments", []), 1):
            icon = "①②③④⑤⑥"[min(i-1, 5)]
            st.markdown(f"""
            <div class='card' style='margin:0.3rem 0; padding: 0.8rem 1rem;'>
                <span style='color:#00b4d8; font-weight:600;'>{icon} </span>
                <span style='font-size:0.9rem;'>{t}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class='info-box' style='margin-top:1rem;'>
            <b>📅 Spray Frequency:</b> {treatment.get("spray_frequency", "N/A")}<br>
            <b>⏱️ Recovery Time:</b> {treatment.get("recovery_time", "N/A")}<br>
            <b>📈 Recovery Prognosis:</b> {treatment.get("recovery_possibility", "N/A")}
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("<div class='section-header'>🌱 Organic Treatments</div>", unsafe_allow_html=True)

        primary_organic = organic_recs.get("primary", {})
        if primary_organic:
            st.markdown(f"""
            <div class='card' style='border-color: rgba(0,230,118,0.4);'>
                <div style='color:#00e676; font-weight:700; font-size:1rem;'>
                    🌿 {primary_organic.get("name", "")}
                </div>
                <div style='font-size:0.8rem; color:#8899bb; margin:0.3rem 0;'>
                    Active: {primary_organic.get("active_ingredient", "")}
                </div>
                <div><b>Dose:</b> {primary_organic.get("dose", "")}</div>
                <div><b>Frequency:</b> {primary_organic.get("frequency", "")}</div>
                <div style='margin-top:0.5rem; font-size:0.85rem;'>
                    {primary_organic.get("how_to_use", "")}
                </div>
                <div style='margin-top:0.5rem;'>
                    {"".join([f"<span class='organic-pill'>✓ {a}</span>" for a in primary_organic.get("advantages", [])[:3]])}
                </div>
            </div>
            """, unsafe_allow_html=True)

        # Additional organic options
        for sec_org in organic_recs.get("secondary", [])[:2]:
            st.markdown(f"""
            <div class='card' style='padding: 0.8rem 1rem; margin: 0.3rem 0'>
                <span style='color:#00e676; font-weight:600;'>🌱 {sec_org.get("name","")}</span>
                &nbsp;&nbsp;<span style='font-size:0.8rem; color:#8899bb;'>{sec_org.get("dose","")}</span>
            </div>
            """, unsafe_allow_html=True)

    # Prevention Methods
    st.markdown("<div class='section-header'>🛡️ Prevention Methods</div>", unsafe_allow_html=True)
    prev_cols = st.columns(2)
    prevention = treatment.get("prevention_methods", [])
    for i, prev in enumerate(prevention):
        with prev_cols[i % 2]:
            st.markdown(f"""
            <div class='card' style='padding:0.7rem 1rem; margin:0.3rem 0;'>
                ✓ <span style='font-size:0.88rem;'>{prev}</span>
            </div>
            """, unsafe_allow_html=True)

    # Risk Warnings
    st.markdown("<div class='section-header'>⚠️ Risk Warnings</div>", unsafe_allow_html=True)
    for warning in treatment.get("risk_warnings", []):
        st.markdown(f"""
        <div class='warning-box' style='margin:0.4rem 0; padding:0.7rem 1rem;'>
            {warning}
        </div>
        """, unsafe_allow_html=True)

# ------------------------------------------------------------------
# Tab 3: Spray Schedule
# ------------------------------------------------------------------
def render_spray_tab(results: dict):
    schedule_data = results.get("spray_schedule")
    if not schedule_data:
        st.info("Run analysis first to generate the spray schedule.")
        return

    schedule = schedule_data.get("schedule", [])
    precautions = schedule_data.get("precautions", [])

    # Summary metrics
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{schedule_data.get("total_applications", 0)}</div>
            <div class='metric-label'>Total Applications</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{schedule_data.get("spray_interval_days", 7)}</div>
            <div class='metric-label'>Days Interval</div>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value'>{schedule_data.get("program_duration_weeks", 0)}</div>
            <div class='metric-label'>Week Program</div>
        </div>""", unsafe_allow_html=True)
    with c4:
        pathogen_colors = {"fungal": "#9c27b0", "bacterial": "#ff8c00", "oomycete": "#ff4444", "mite": "#ff6b35", "healthy": "#00e676"}
        ptype = schedule_data.get("pathogen_type", "fungal")
        st.markdown(f"""
        <div class='metric-card'>
            <div class='metric-value' style='font-size:1.2rem; color:{pathogen_colors.get(ptype,"#00b4d8")};'>{ptype.capitalize()}</div>
            <div class='metric-label'>Pathogen Type</div>
        </div>""", unsafe_allow_html=True)

    # Weather advisory
    weather_adv = schedule_data.get("weather_advisory", "")
    if weather_adv:
        st.markdown(f"""
        <div class='info-box' style='margin:1rem 0;'>
            🌤️ <b>Weather Advisory:</b> {weather_adv}
        </div>
        """, unsafe_allow_html=True)

    # Schedule Table
    st.markdown("<div class='section-header'>📅 Spray Schedule</div>", unsafe_allow_html=True)

    if schedule:
        df = pd.DataFrame(schedule).rename(columns={
            "application_no": "#",
            "date": "Date",
            "day_name": "Day",
            "product": "Product",
            "dose": "Dose",
            "type": "Type",
            "mode_of_action": "Mode of Action",
            "timing": "Best Timing",
            "organic_alternative": "Organic Alternative",
            "weather_note": "⚠️ Note"
        })
        display_cols = ["#", "Date", "Day", "Product", "Dose", "Type", "Mode of Action", "Best Timing", "Organic Alternative"]
        if "⚠️ Note" in df.columns:
            display_cols.append("⚠️ Note")

        st.dataframe(
            df[display_cols],
            use_container_width=True,
            height=min(450, len(schedule) * 50 + 80),
            hide_index=True
        )

        # Download button
        csv_data = df[display_cols].to_csv(index=False).encode()
        st.download_button(
            label="📥 Download Spray Schedule (CSV)",
            data=csv_data,
            file_name=f"spray_schedule_{schedule_data.get('disease','plant')}_{datetime.now().strftime('%Y%m%d')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    # Precautions
    st.markdown("<div class='section-header'>⚕️ Safety Precautions</div>", unsafe_allow_html=True)
    prec_cols = st.columns(2)
    for i, prec in enumerate(precautions):
        with prec_cols[i % 2]:
            st.markdown(f"""
            <div class='card' style='padding:0.6rem 1rem; margin:0.25rem 0; font-size:0.85rem;'>
                {prec}
            </div>
            """, unsafe_allow_html=True)

    # Resistance management
    st.markdown("<div class='section-header'>🔄 Resistance Management</div>", unsafe_allow_html=True)
    for note in schedule_data.get("resistance_management", []):
        st.markdown(f"<div class='info-box' style='padding:0.6rem 1rem; margin:0.25rem 0; font-size:0.85rem;'>🧬 {note}</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------
# Tab 4: Disease Heat Map
# ------------------------------------------------------------------
def render_heatmap_tab(results: dict):
    heatmap_img = results.get("heatmap")
    multi_heatmap = results.get("multi_heatmap")
    annotated_img = results.get("annotated_img")
    original_img = results.get("original_img")

    st.markdown("<div class='section-header'>🌡️ Disease Heat Map Analysis</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class='info-box'>
        🔬 The heatmap uses <b>gradient saliency analysis</b> to highlight regions the AI model focused on when making its prediction.
        <b>Red/yellow regions</b> indicate high disease concentration; <b>blue regions</b> indicate healthier tissue.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        if original_img:
            st.markdown("**📷 Original Image**")
            st.image(original_img, use_container_width=True)
    with col2:
        if heatmap_img:
            st.markdown("**🌡️ Disease Heat Map**")
            st.image(heatmap_img, use_container_width=True)
        else:
            st.image(original_img, caption="Heatmap loading...", use_container_width=True)

    if multi_heatmap and len(results.get("leaf_results", [])) > 1:
        st.markdown("<div class='section-header'>🍃 Multi-Leaf Severity Map</div>", unsafe_allow_html=True)
        cols = st.columns(2)
        with cols[0]:
            if annotated_img:
                st.image(annotated_img, caption="Leaf Detection Result", use_container_width=True)
        with cols[1]:
            st.image(multi_heatmap, caption="Multi-Leaf Severity Heatmap", use_container_width=True)

        # Legend
        severity_colors = {
            "🔴 Critical": "#FF0000", "🟠 High": "#FF6600",
            "🟡 Moderate": "#FFA500", "🟢 Low": "#90EE90", "✅ Healthy": "#00FF7F"
        }
        legend_html = "<div style='display:flex; gap:1rem; flex-wrap:wrap; margin-top:0.5rem;'>"
        for label, color in severity_colors.items():
            legend_html += f"<div style='display:flex; align-items:center; gap:0.4rem;'><div style='width:14px;height:14px;background:{color};border-radius:3px;'></div><span style='font-size:0.8rem;'>{label}</span></div>"
        legend_html += "</div>"
        st.markdown(legend_html, unsafe_allow_html=True)

# ------------------------------------------------------------------
# Tab 5: Weather & Risk
# ------------------------------------------------------------------
def render_weather_tab(results: dict, models: dict):
    weather = results.get("weather_data")
    weather_risk = results.get("weather_risk")

    if not weather:
        with st.spinner("Fetching weather data..."):
            weather = models["weather_integration"].get_weather(
                st.session_state.city_lat, st.session_state.city_lon
            )
            st.session_state.weather_data = weather

    if weather.get("error"):
        st.error("Weather data unavailable. Please check your internet connection.")
        return

    # Current conditions
    st.markdown("<div class='section-header'>☁️ Current Weather Conditions</div>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style='text-align:center; font-size:0.85rem; color:#8899bb; margin-bottom:1rem;'>
        📍 {st.session_state.city_name} | Last updated: {weather.get("timestamp","N/A")}
    </div>
    """, unsafe_allow_html=True)

    wc1, wc2, wc3, wc4 = st.columns(4)
    weather_metrics = [
        (wc1, f"{weather.get('temperature', 0):.1f}°C", "🌡️", "Temperature"),
        (wc2, f"{weather.get('humidity', 0)}%", "💧", "Humidity"),
        (wc3, f"{weather.get('precipitation', 0):.1f}mm", "🌧️", "Precipitation"),
        (wc4, f"{weather.get('wind_speed', 0):.1f}km/h", "💨", "Wind Speed"),
    ]
    for col, val, icon, label in weather_metrics:
        with col:
            st.markdown(f"""
            <div class='weather-card'>
                <div style='font-size:1.8rem;'>{icon}</div>
                <div class='weather-metric-val'>{val.split('°')[0] if '°' in val else val.split('%')[0] if '%' in val else val.split('m')[0]}</div>
                <div class='weather-metric-unit'>{val.replace(val.split('/')[0].replace('.','').replace('-',''),'') if '/' in val else ('°C' if '°' in val else '%' if '%' in val else val[-2:] if len(val)>3 else '')}</div>
                <div style='font-size:0.8rem; color:#8899bb; margin-top:0.3rem;'>{label}</div>
                <div style='font-size:0.85rem; color:#f0f4ff; margin-top:0.2rem;'><b>{val}</b></div>
            </div>
            """, unsafe_allow_html=True)

    # Description
    st.markdown(f"""
    <div class='card' style='text-align:center; margin:1rem 0;'>
        Conditions: <b style='color:#00b4d8;'>{weather.get("description","N/A")}</b>
    </div>
    """, unsafe_allow_html=True)

    # Disease Risk Gauge
    if weather_risk:
        st.markdown("<div class='section-header'>🎯 Disease Risk Assessment</div>", unsafe_allow_html=True)

        risk_score = weather_risk.get("risk_score", 0)
        risk_level = weather_risk.get("risk_level", "Low")
        risk_color = weather_risk.get("risk_color", "#4CAF50")

        col_gauge, col_factors = st.columns([1, 2])
        with col_gauge:
            st.markdown(f"""
            <div class='card risk-gauge'>
                <div class='risk-score' style='color:{risk_color};'>{risk_score}</div>
                <div style='font-size:0.75rem; color:#8899bb;'>Disease Risk Index</div>
                <div class='risk-label' style='color:{risk_color};'>
                    {"🚨" if risk_score>=80 else "⚠️" if risk_score>=60 else "🟡" if risk_score>=35 else "✅"} {risk_level} Risk
                </div>
                <div style='margin-top:0.5rem; font-size:0.75rem; color:#8899bb;'>
                    Pathogen: {weather_risk.get("pathogen_type","fungal").capitalize()}
                </div>
                <div style='margin-top:0.3rem; font-size:0.8rem; color:#00b4d8;'>
                    {weather_risk.get("forecast_risk_days", 0)}/7 high-risk forecast days
                </div>
            </div>
            """, unsafe_allow_html=True)

        with col_factors:
            st.markdown("**Contributing Risk Factors:**")
            for factor in weather_risk.get("contributing_factors", ["No major risk factors identified"]):
                st.markdown(f"""
                <div class='warning-box' style='padding:0.5rem 1rem; margin:0.3rem 0; font-size:0.85rem;'>
                    ⚡ {factor}
                </div>
                """, unsafe_allow_html=True)

    # 7-day forecast
    forecast = weather.get("forecast", [])
    if forecast:
        st.markdown("<div class='section-header'>📅 7-Day Forecast</div>", unsafe_allow_html=True)
        render_weather_forecast(forecast)

        # Forecast table
        fc_df = pd.DataFrame([{
            "Date": f["date"],
            "Max °C": f["temp_max"],
            "Min °C": f["temp_min"],
            "Rain (mm)": f["precipitation"],
            "Humidity% (max)": f["humidity_max"],
            "Wind (km/h)": f["wind_max"],
            "Conditions": f["description"]
        } for f in forecast])
        st.dataframe(fc_df, use_container_width=True, hide_index=True, height=290)

# ------------------------------------------------------------------
# Main App
# ------------------------------------------------------------------
def main():
    render_sidebar()

    # Header
    st.markdown("""
    <div class='main-header'>
        <h1>🌿 PlantGuard AI</h1>
        <p>Multi-Leaf Disease Detection · Vision AI · RAG + Gemini · Weather Risk · Smart Advisory</p>
    </div>
    """, unsafe_allow_html=True)

    # Load models
    with st.spinner("🔄 Initializing AI models... (first load may take ~60 seconds)"):
        try:
            models = load_all_models()
        except Exception as e:
            st.error(f"❌ Failed to load models: {e}\n\nPlease run: `pip install -r requirements.txt`")
            st.stop()

    # Upload section
    st.markdown("<div class='section-header'>📤 Upload Plant Image</div>", unsafe_allow_html=True)

    up_col, info_col = st.columns([2, 1])
    with up_col:
        uploaded_file = st.file_uploader(
            "Drop a plant leaf image here",
            type=["jpg", "jpeg", "png", "webp", "bmp"],
            label_visibility="collapsed",
            key="plant_image_uploader"
        )

    with info_col:
        st.markdown("""
        <div class='card' style='height:100%; min-height:120px;'>
            <b style='color:#00e676;'>📋 Supported Crops</b><br>
            <div style='font-size:0.8rem; color:#8899bb; margin-top:0.5rem; line-height:1.8;'>
                🍎 Apple &nbsp; 🍇 Grape &nbsp; 🍅 Tomato<br>
                🌽 Corn &nbsp; 🥔 Potato &nbsp; 🍑 Peach<br>
                🫑 Pepper &nbsp; 🍓 Strawberry &nbsp; 🍊 Orange<br>
                🫐 Blueberry &nbsp; 🍒 Cherry &nbsp; + more
            </div>
        </div>
        """, unsafe_allow_html=True)

    if uploaded_file:
        image = Image.open(uploaded_file).convert("RGB")

        # Show preview + analyze button
        prev_col, btn_col = st.columns([3, 1])
        with prev_col:
            st.image(image, caption=f"Uploaded: {uploaded_file.name}", use_container_width=True)
        with btn_col:
            st.markdown("<br><br>", unsafe_allow_html=True)
            analyze_clicked = st.button("🔬 Analyze", use_container_width=True, type="primary")

        if analyze_clicked or st.session_state.get("last_results") is not None:
            if analyze_clicked:
                # Run full analysis
                with st.status("🧠 Running AI Analysis...", expanded=True) as status:
                    results = {}

                    # Step 1: Multi-leaf detection
                    st.write("🔍 Detecting leaves with OpenCV...")
                    leaves, annotated_img = models["leaf_detector"].detect_leaves(image)
                    results["annotated_img"] = annotated_img
                    results["original_img"] = image

                    # Step 2: Get the best leaf crop for primary prediction
                    # ⚠️ The model is trained on isolated leaf images (PlantVillage).
                    # Predicting on a full scene (fruits, soil, background) gives wrong results.
                    # Always predict on the best detected leaf crop first.
                    st.write("🔬 Classifying with MobileNetV2 Vision AI...")

                    primary_leaf = leaves[0]  # highest shape-score leaf
                    is_fallback = (primary_leaf.get("shape_score", 0) == 0)

                    # Primary prediction: best leaf crop
                    primary_crop = primary_leaf["image"]
                    all_preds = models["predictor"].predict(primary_crop, top_k=5)
                    results["predictions"] = all_preds
                    results["used_full_image"] = is_fallback

                    # Step 2b: Classify remaining leaf crops individually
                    leaf_results = []
                    for i, leaf in enumerate(leaves):
                        if i == 0:
                            preds_leaf = all_preds  # reuse primary result
                        else:
                            preds_leaf = models["predictor"].predict(leaf["image"], top_k=3)
                        leaf["prediction"] = preds_leaf[0]
                        leaf["is_healthy"] = preds_leaf[0]["is_healthy"]
                        leaf["severity"] = preds_leaf[0]["severity"]
                        leaf_results.append(leaf)

                    # Canonical top prediction = primary leaf crop result
                    top_pred = all_preds[0]
                    results["leaf_results"] = leaf_results

                    # Step 3: Fetch weather
                    st.write("🌤️ Fetching weather data...")
                    weather = models["weather_integration"].get_weather(
                        st.session_state.city_lat, st.session_state.city_lon
                    )
                    results["weather_data"] = weather

                    # Step 4: Weather risk
                    weather_risk = models["weather_integration"].compute_disease_risk(
                        weather, top_pred["disease"]
                    )
                    results["weather_risk"] = weather_risk

                    # Step 5: RAG + AI Explanation
                    st.write("🧠 Generating AI explanation with RAG + Gemini...")
                    explanation = models["rag_explainer"].generate_explanation(
                        disease_label=top_pred["label"],
                        plant=top_pred["plant"],
                        disease=top_pred["disease"],
                        confidence=top_pred["confidence"],
                        weather_context=weather
                    )
                    results["explanation"] = explanation

                    # Step 6: Treatment plan
                    st.write("💊 Building treatment recommendations...")
                    treatment = models["treatment_advisor"].get_treatment_plan(
                        disease_label=top_pred["label"],
                        plant=top_pred["plant"],
                        disease=top_pred["disease"],
                        severity=top_pred["severity"],
                        is_healthy=top_pred["is_healthy"],
                        weather_context=weather
                    )
                    results["treatment"] = treatment

                    # Step 7: Organic recommendations
                    organic_recs = models["organic_advisor"].get_organic_recommendations(top_pred["label"])
                    results["organic_recs"] = organic_recs

                    # Step 8: Spray schedule
                    st.write("📅 Generating spray schedule...")
                    spray = models["spray_generator"].generate_schedule(
                        disease=top_pred["disease"],
                        plant=top_pred["plant"],
                        severity=top_pred["severity"],
                        pathogen_type=weather_risk.get("pathogen_type", "fungal"),
                        is_healthy=top_pred["is_healthy"],
                        weather_context=weather
                    )
                    results["spray_schedule"] = spray

                    # Step 9: Heatmap
                    st.write("🌡️ Generating disease heat map...")
                    heatmap = models["heatmap_generator"].generate_gradcam_heatmap(
                        image=image,
                        predictor=models["predictor"],
                        target_class_idx=all_preds[0]["index"],
                    )
                    results["heatmap"] = heatmap

                    # Multi-leaf heatmap
                    if len(leaf_results) > 1:
                        multi_hm = models["heatmap_generator"].generate_multi_leaf_heatmap(
                            image, leaf_results
                        )
                        results["multi_heatmap"] = multi_hm

                    st.session_state.last_results = results
                    status.update(label="✅ Analysis Complete!", state="complete", expanded=False)

            # Render results in tabs
            results = st.session_state.last_results
            if results:
                st.markdown("---")

                top = results["predictions"][0]
                sev_color = {"Critical": "#ff4444", "High": "#ff8c00", "Moderate": "#ffc107",
                             "Low": "#4caf50", "Healthy": "#00e676"}.get(top.get("severity", "Moderate"), "#ffc107")

                st.markdown(f"""
                <div style='text-align:center; padding:0.5rem; margin-bottom:1rem;
                    background: linear-gradient(135deg, {sev_color}11, {sev_color}05);
                    border: 1px solid {sev_color}44; border-radius: 12px;'>
                    <span style='font-size:1.1rem; font-weight:700; color:{sev_color};'>
                        {"✅ Plant appears HEALTHY!" if top["is_healthy"] else f"🔬 Detected: {top['plant']} — {top['disease']}"}
                    </span>
                    &nbsp;&nbsp;
                    <span style='color:#8899bb;'>({top['confidence']:.1f}% confidence)</span>
                </div>
                """, unsafe_allow_html=True)

                tab1, tab2, tab3, tab4, tab5 = st.tabs([
                    "🔬 Analysis",
                    "💊 Treatment",
                    "📅 Spray Schedule",
                    "🌡️ Heat Map",
                    "🌤️ Weather & Risk"
                ])

                with tab1:
                    render_analysis_tab(results, models)
                with tab2:
                    render_treatment_tab(results)
                with tab3:
                    render_spray_tab(results)
                with tab4:
                    render_heatmap_tab(results)
                with tab5:
                    render_weather_tab(results, models)

    else:
        # Welcome state
        st.markdown("""
        <div style='text-align:center; padding: 4rem 2rem;'>
            <div style='font-size: 6rem; margin-bottom: 1.5rem; animation: pulse 2s infinite;'>🌿</div>
            <h2 style='color: #00e676; font-family: Outfit; font-weight: 700;'>Upload a Plant Leaf Image to Begin</h2>
            <p style='color: #8899bb; max-width: 600px; margin: 0 auto; font-size: 1rem; line-height: 1.8;'>
                PlantGuard AI analyzes plant leaves to detect diseases using Vision AI, explains the diagnosis with
                RAG + Gemini, and provides comprehensive treatment plans, spray schedules, and weather-based risk assessment.
            </p>
            <div style='display:flex; justify-content:center; gap:2rem; margin-top:2.5rem; flex-wrap:wrap;'>
                <div style='text-align:center;'>
                    <div style='font-size:2rem;'>🔬</div>
                    <div style='font-size:0.8rem; color:#8899bb; margin-top:0.3rem;'>38 Disease Classes</div>
                </div>
                <div style='text-align:center;'>
                    <div style='font-size:2rem;'>🍃</div>
                    <div style='font-size:0.8rem; color:#8899bb; margin-top:0.3rem;'>Multi-Leaf Detection</div>
                </div>
                <div style='text-align:center;'>
                    <div style='font-size:2rem;'>🧠</div>
                    <div style='font-size:0.8rem; color:#8899bb; margin-top:0.3rem;'>RAG + Gemini AI</div>
                </div>
                <div style='text-align:center;'>
                    <div style='font-size:2rem;'>🌤️</div>
                    <div style='font-size:0.8rem; color:#8899bb; margin-top:0.3rem;'>Live Weather Risk</div>
                </div>
                <div style='text-align:center;'>
                    <div style='font-size:2rem;'>📅</div>
                    <div style='font-size:0.8rem; color:#8899bb; margin-top:0.3rem;'>Spray Scheduler</div>
                </div>
                <div style='text-align:center;'>
                    <div style='font-size:2rem;'>🌡️</div>
                    <div style='font-size:0.8rem; color:#8899bb; margin-top:0.3rem;'>Disease Heatmap</div>
                </div>
            </div>
        </div>
        <style>
            @keyframes pulse {
                0%, 100% { transform: scale(1); }
                50% { transform: scale(1.05); }
            }
        </style>
        """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
