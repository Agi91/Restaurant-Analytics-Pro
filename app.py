# ==============================================================================
# PROJECT: RESTAURANT-ANALYTICS-PRO
# MODULE: NEXUS INTELLIGENCE ENGINE (HYBRID THEME ARCHITECTURE)
# ARCHITECT: UMASHANKAR SAHU
# VERSION: 6.0.0 (ULTIMATE EXPANDED EDITION)
# ==============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
import time
import datetime
import os

# ------------------------------------------------------------------------------
# 1. SYSTEM INITIALIZATION & STATE MANAGEMENT
# ------------------------------------------------------------------------------
def initialize_nexus_core():
    """Initializes the structural configuration for the Nexus engine."""
    st.set_page_config(
        page_title="Nexus Intelligence Pro | AI Market Analysis",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="collapsed"
    )

initialize_nexus_core()

# Theme Synchronization Logic
if 'nexus_theme' not in st.session_state:
    st.session_state.nexus_theme = 'Night'

# High-Precision Performance Counter
if 'execution_identity' not in st.session_state:
    st.session_state.execution_identity = time.time()

# ------------------------------------------------------------------------------
# 2. DYNAMIC DESIGN SYSTEM (NIGHT & DAY ARCHITECTURE)
# ------------------------------------------------------------------------------
def apply_dynamic_styling(mode):
    """Injects high-fidelity CSS based on the selected theme mode."""
    
    # Theme Color Matrix
    if mode == 'Night':
        ui_bg = "#05070A"
        ui_text = "#E2E8F0"
        ui_card = "rgba(30, 41, 59, 0.5)"
        ui_hero = "linear-gradient(165deg, #0F172A 0%, #030712 100%)"
        ui_border = "rgba(56, 189, 248, 0.3)"
        ui_nav = "rgba(15, 23, 42, 0.98)"
        ui_tab_bg = "#111827"
    else:
        ui_bg = "#F8FAFC"
        ui_text = "#0F172A"
        ui_card = "rgba(255, 255, 255, 0.95)"
        ui_hero = "linear-gradient(165deg, #E2E8F0 0%, #FFFFFF 100%)"
        ui_border = "rgba(15, 23, 42, 0.1)"
        ui_nav = "rgba(255, 255, 255, 0.98)"
        ui_tab_bg = "#E2E8F0"

    st.markdown(f"""
        <style>
        /* Core Application Surface */
        .stApp {{ 
            background-color: {ui_bg}; 
            color: {ui_text}; 
            font-family: 'Inter', sans-serif; 
            transition: background-color 0.8s ease, color 0.8s ease;
        }}
        
        /* Enterprise Navigation Bar */
        .nav-header {{
            display: flex; 
            justify-content: space-between; 
            align-items: center;
            padding: 25px 50px; 
            background: {ui_nav};
            border-bottom: 4px solid #38BDF8; 
            border-radius: 0 0 35px 35px;
            margin-bottom: 45px; 
            box-shadow: 0 20px 50px rgba(0,0,0,0.15);
        }}

        /* Strategic Hero Controller Section */
        .hero-container {{
            background: {ui_hero};
            border: 1px solid {ui_border};
            padding: 55px; 
            border-radius: 40px; 
            margin-bottom: 55px;
            box-shadow: 0 30px 80px rgba(0,0,0,0.1);
        }}

        /* Advanced Intelligence Cards */
        .metric-card-wrapper {{
            background: {ui_card};
            border-top: 6px solid #38BDF8;
            padding: 40px 25px; 
            border-radius: 25px; 
            text-align: center;
            transition: all 0.6s cubic-bezier(0.165, 0.84, 0.44, 1);
            box-shadow: 0 12px 30px rgba(0,0,0,0.1);
            height: 100%;
        }}
        .metric-card-wrapper:hover {{
            transform: translateY(-15px) scale(1.03);
            box-shadow: 0 25px 60px rgba(56, 189, 248, 0.35);
            border-top: 6px solid #10B981;
        }}
        
        /* Metric Typography Architecture */
        .metric-title {{ 
            color: #94A3B8; 
            font-size: 14px; 
            letter-spacing: 4px; 
            text-transform: uppercase; 
            font-weight: 800; 
            margin-bottom: 10px;
        }}
        .metric-value {{ 
            color: {ui_text}; 
            font-size: 48px; 
            font-weight: 900; 
            margin: 15px 0; 
        }}
        .metric-delta {{ 
            color: #10B981; 
            font-size: 15px; 
            font-weight: 700; 
            letter-spacing: 1px;
        }}

        /* Interaction Elements */
        .stButton>button {{
            width: 100%; 
            background: linear-gradient(90deg, #0EA5E9 0%, #38BDF8 100%);
            color: white; 
            font-weight: 900; 
            border: none; 
            padding: 18px;
            border-radius: 18px; 
            text-transform: uppercase; 
            letter-spacing: 3px;
            transition: 0.5s ease;
        }}

        /* Enhanced Tabs Component */
        .stTabs [data-baseweb="tab-list"] {{ gap: 30px; padding: 15px; }}
        .stTabs [data-baseweb="tab"] {{
            height: 65px; background: {ui_tab_bg}; border-radius: 18px 18px 0 0;
            padding: 0 45px; color: #94A3B8; font-weight: 700;
        }}
        .stTabs [aria-selected="true"] {{ 
            background: #38BDF8 !important; color: white !important; 
        }}

        /* Stealth UI Components */
        header, footer {{ visibility: hidden; }}
        [data-testid="stSidebar"] {{ display: none; }}
        </style>
    """, unsafe_allow_html=True)

# Execute Theme Injection
apply_dynamic_styling(st.session_state.nexus_theme)

# ------------------------------------------------------------------------------
# 3. CORE DATA PROCESSING ENGINE
# ------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_and_initialize_dataset():
    """
    Ingests raw market data and applies high-level cleaning protocols.
    """
    try:
        data_stream = pd.read_csv("dataset.csv")
        data_stream['Average Cost for two'] = pd.to_numeric(data_stream['Average Cost for two'], errors='coerce').fillna(0)
        data_stream['Aggregate rating'] = pd.to_numeric(data_stream['Aggregate rating'], errors='coerce').fillna(0.0)
        data_stream['Votes'] = pd.to_numeric(data_stream['Votes'], errors='coerce').fillna(0)
        data_stream['Price range'] = pd.to_numeric(data_stream['Price range'], errors='coerce').fillna(1)
        data_stream['Latitude'] = pd.to_numeric(data_stream['Latitude'], errors='coerce').fillna(0.0)
        data_stream['Longitude'] = pd.to_numeric(data_stream['Longitude'], errors='coerce').fillna(0.0)
        data_stream['City'] = data_stream['City'].fillna('Unknown Market').str.strip()
        data_stream['Restaurant Name'] = data_stream['Restaurant Name'].fillna('Anonymous Entity').str.strip()
        data_stream['Cuisines'] = data_stream['Cuisines'].fillna('Multicuisine')
        data_stream['Locality'] = data_stream['Locality'].fillna('General Area')
        return data_stream
    except Exception as critical_error:
        st.error(f"SYSTEM FAILURE IN DATA CORE: {str(critical_error)}")
        return pd.DataFrame()

df = load_and_initialize_dataset()

# ------------------------------------------------------------------------------
# 4. TOP-LEVEL NAVIGATION & THEME CONTROLLER
# ------------------------------------------------------------------------------
st.markdown(f"""
    <div class="nav-header">
        <div>
            <h1 style='color:#38BDF8; margin:0; font-size:36px; letter-spacing:-2px;'>NEXUS <span style='color:{"white" if st.session_state.nexus_theme == "Night" else "#0F172A"}; font-weight:200;'>ULTIMATE</span></h1>
        </div>
        <div style='display:flex; gap:35px; align-items:center;'>
            <div style="background: rgba(16, 185, 129, 0.1); padding: 8px 20px; border-radius: 30px; border: 1px solid rgba(16, 185, 129, 0.3);">
                <span style='color:#10B981; font-weight:800; font-size:13px; letter-spacing:1px;'>● LIVE NEURAL FEED</span>
            </div>
            <span style='color:#64748B; border-left: 1px solid #334155; padding-left:25px; font-family:monospace; font-size:14px; font-weight:bold;'>RESTAURANT-ANALYTICS-PRO</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

# Theme Toggle Layer
tc1, tc2 = st.columns([8.5, 1.5])
with tc2:
    if st.button(f"🌓 SWITCH TO {'DAY' if st.session_state.nexus_theme == 'Night' else 'NIGHT'}"):
        st.session_state.nexus_theme = 'Day' if st.session_state.nexus_theme == 'Night' else 'Night'
        st.rerun()

# ------------------------------------------------------------------------------
# 5. ENTERPRISE MARKET CONTROLLER
# ------------------------------------------------------------------------------
st.markdown('<div class="hero-container">', unsafe_allow_html=True)
st.markdown("### 🔍 Market Intelligence Controller")
st.markdown("<p style='color:#64748B; margin-bottom:35px;'>Configure analytic parameters to synthesize multi-dimensional market reports.</p>", unsafe_allow_html=True)

filter_col_1, filter_col_2, filter_col_3 = st.columns([2, 1.3, 0.7])

with filter_col_2:
    master_city_list = sorted(df['City'].unique())
    selected_city_node = st.selectbox("📍 SELECT GEOGRAPHIC CLUSTER", master_city_list)

city_filtered_context = df[df['City'] == selected_city_node].copy()

with filter_col_1:
    entity_options = ["Global Market Summary"] + sorted(city_filtered_context['Restaurant Name'].unique().tolist())
    selected_entity_node = st.selectbox("🎯 TARGET ENTITY SELECTION", entity_options)

with filter_col_3:
    st.markdown("<br>", unsafe_allow_html=True)
    execution_trigger = st.button("SYNTHESIZE")
st.markdown('</div>', unsafe_allow_html=True)

# Final Data Synthesis
if selected_entity_node == "Global Market Summary":
    active_dataset = city_filtered_context
else:
    active_dataset = city_filtered_context[city_filtered_context['Restaurant Name'] == selected_entity_node]

# ------------------------------------------------------------------------------
# 6. DYNAMIC KPI CALCULATION ENGINE
# ------------------------------------------------------------------------------
def compute_executive_metrics(target_df):
    if target_df.empty: return 0, 0.0, 0, 0.0
    mean_cost = int(target_df['Average Cost for two'].mean())
    mean_rating = round(target_df['Aggregate rating'].mean(), 2)
    entity_count = len(target_df)
    engagement_index = round(target_df['Votes'].sum() / 1000, 1)
    return mean_cost, mean_rating, entity_count, engagement_index

kpi_cost, kpi_rating, kpi_count, kpi_heat = compute_executive_metrics(active_dataset)

# ------------------------------------------------------------------------------
# 7. DASHBOARD DISPLAY: METRIC GRID
# ------------------------------------------------------------------------------
m_col_1, m_col_2, m_col_3, m_col_4 = st.columns(4)

with m_col_1:
    st.markdown(f'''<div class="metric-card-wrapper"><p class="metric-title">Avg Market Cost</p><p class="metric-value">₹{kpi_cost:,}</p>
    <p class="metric-delta">↑ STABLE TREND</p></div>''', unsafe_allow_html=True)
with m_col_2:
    st.markdown(f'''<div class="metric-card-wrapper"><p class="metric-title">Performance Grade</p><p class="metric-value">{kpi_rating} ★</p>
    <p class="metric-delta" style="color:#FACC15;">VERIFIED SIGNAL</p></div>''', unsafe_allow_html=True)
with m_col_3:
    st.markdown(f'''<div class="metric-card-wrapper"><p class="metric-title">Market Capacity</p><p class="metric-value">{kpi_count}</p>
    <p class="metric-delta" style="color:#38BDF8;">ACTIVE NODES</p></div>''', unsafe_allow_html=True)
with m_col_4:
    st.markdown(f'''<div class="metric-card-wrapper"><p class="metric-title">Engagement Index</p><p class="metric-value">{kpi_heat}k</p>
    <p class="metric-delta">HEAT: HIGH</p></div>''', unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 8. ANALYTICAL WORKSPACE (TABS ARCHITECTURE)
# ------------------------------------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
tab_geospatial, tab_competitive, tab_prediction = st.tabs([
    "📍 Geospatial Engine", "📈 Competitive Intelligence", "🔮 Neural Predictor Pro"
])

# Plotly Template Logic
active_template = "plotly_dark" if st.session_state.nexus_theme == 'Night' else "plotly_white"

with tab_geospatial:
    geo_main, geo_side = st.columns([2.6, 1])
    with geo_main:
        st.markdown("#### Neural Map Visualization")
        clean_map_df = active_dataset[(active_dataset['Latitude'] != 0) & (active_dataset['Longitude'] != 0)]
        if not clean_map_df.empty:
            fig_map = px.scatter_mapbox(
                clean_map_df, lat="Latitude", lon="Longitude", color="Aggregate rating", 
                size="Votes", hover_name="Restaurant Name", color_continuous_scale="Turbo",
                zoom=11 if selected_entity_node == "Global Market Summary" else 13
            )
            fig_map.update_layout(
                mapbox_style="carto-darkmatter" if st.session_state.nexus_theme == 'Night' else "carto-positron", 
                margin={"r":0,"t":0,"l":0,"b":0}, height=650
            )
            st.plotly_chart(fig_map, use_container_width=True)

    with geo_side:
        st.markdown("#### Market Observations")
        if not active_dataset.empty:
            st.info(f"**Cluster Density:** Peak in {active_dataset['Locality'].mode()[0]}.")
            st.success(f"**Dominant Segment:** {active_dataset['Cuisines'].iloc[0].split(',')[0]}.")
            st.markdown("---")
            st.dataframe(city_filtered_context.sort_values(by='Aggregate rating', ascending=False).head(5)[['Restaurant Name', 'Aggregate rating', 'Votes']], use_container_width=True, height=280)

with tab_competitive:
    st.markdown("#### Quantitative Market Intelligence")
    intel_col_left, intel_col_right = st.columns(2)
    with intel_col_left:
        cuisine_data = city_filtered_context['Cuisines'].str.split(',').explode().str.strip().value_counts().head(12)
        fig_pie = px.pie(values=cuisine_data.values, names=cuisine_data.index, title="Cuisine Penetration", template=active_template, hole=0.45)
        st.plotly_chart(fig_pie, use_container_width=True)
    with intel_col_right:
        fig_scatter = px.scatter(city_filtered_context, x="Average Cost for two", y="Aggregate rating", size="Votes", color="Aggregate rating", template=active_template, title="Price vs. Performance")
        st.plotly_chart(fig_scatter, use_container_width=True)

with tab_prediction:
    st.markdown("#### Neural Predictive Simulation")
    pred_left, pred_right = st.columns([1, 1.6])
    with pred_left:
        st.markdown('<div class="hero-container" style="padding:30px; border-radius:20px;">', unsafe_allow_html=True)
        i_cost = st.number_input("Target Cost", value=int(kpi_cost) if kpi_cost > 0 else 500)
        i_votes = st.slider("Predicted Votes", 0, 20000, 1500)
        i_tier = st.selectbox("Market Tier", [1, 2, 3, 4], index=1)
        st.markdown('</div>', unsafe_allow_html=True)
    with pred_right:
        if st.button("EXECUTE NEURAL SIMULATION"):
            model = RandomForestRegressor(n_estimators=100).fit(df[['Average Cost for two', 'Votes', 'Price range']], df['Aggregate rating'])
            pred = model.predict([[i_cost, i_votes, i_tier]])[0]
            st.markdown(f"<div style='text-align:center; padding:55px; border:2px dashed #38BDF8; border-radius:30px; background:rgba(56,189,248,0.06);'><h1 style='font-size:100px;'>{pred:.2f}</h1><p>NEURAL RATING FORECAST</p></div>", unsafe_allow_html=True)

# ------------------------------------------------------------------------------
# 9. EXECUTIVE FOOTER ARCHITECTURE
# ------------------------------------------------------------------------------
st.markdown('<div class="nexus-spacer"></div><div class="nexus-divider"></div>', unsafe_allow_html=True)
latency = round(time.time() - st.session_state.execution_identity, 2)
st.markdown(f"""
    <div style="text-align: center; color: #64748B; font-size: 14px; padding-bottom: 70px;">
        <p><span style="letter-spacing: 3px; font-weight: 300;">RESTAURANT-ANALYTICS-PRO</span> | ARCHITECTURE BY <span style="color:#38BDF8; font-weight:bold;">UMASHANKAR SAHU</span></p>
        <p style="font-size:11px; letter-spacing: 2px;">PROPRIETARY AI ENGINES | LATENCY: {latency}s</p>
    </div>
""", unsafe_allow_html=True)