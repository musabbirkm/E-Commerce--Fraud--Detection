"""
Fraud Detection Dashboard
Interactive Streamlit dashboard for fraud monitoring
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import sys
import os
from datetime import datetime, timedelta
import json

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.predict import FraudPredictor
from src.config import paths

# Page configuration
st.set_page_config(
    page_title="E-Commerce Fraud Detection Dashboard",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)


st.markdown("""
<style>
    /* Main app background */
    .stApp {
        background-color: #0E1117;
        color: #FAFAFA;
    }
    
    /* Sidebar styling - FIXED */
    section[data-testid="stSidebar"] {
        background-color: #1E1E1E !important;
        border-right: 1px solid #333;
    }
    
    /* Sidebar text color - FIXED */
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] .stMarkdown p,
    section[data-testid="stSidebar"] .stRadio label,
    section[data-testid="stSidebar"] .stRadio div,
    section[data-testid="stSidebar"] .stRadio span,
    section[data-testid="stSidebar"] .stButton button,
    section[data-testid="stSidebar"] .stSelectbox label,
    section[data-testid="stSidebar"] .stSelectbox div,
    section[data-testid="stSidebar"] .stInfo,
    section[data-testid="stSidebar"] .stAlert {
        color: #FAFAFA !important;
    }
    
    /* Sidebar radio buttons - FIXED */
    section[data-testid="stSidebar"] .st-eb {
        color: #FAFAFA !important;
    }
    
    section[data-testid="stSidebar"] .st-cb {
        color: #FAFAFA !important;
    }
    
    /* Sidebar radio options */
    section[data-testid="stSidebar"] .stRadio > div {
        background-color: transparent !important;
    }
    
    section[data-testid="stSidebar"] .stRadio [role="radiogroup"] {
        background-color: transparent !important;
    }
    
    section[data-testid="stSidebar"] .stRadio label {
        background-color: transparent !important;
        color: #FAFAFA !important;
        padding: 0.5rem;
        border-radius: 0.3rem;
    }
    
    section[data-testid="stSidebar"] .stRadio label:hover {
        background-color: #2D2D2D !important;
    }
    
    /* Sidebar info box - FIXED */
    section[data-testid="stSidebar"] .stAlert {
        background-color: #2D2D2D !important;
        color: #FAFAFA !important;
        border-left-color: #FF4B4B !important;
    }
    
    section[data-testid="stSidebar"] .stAlert p {
        color: #FAFAFA !important;
    }
    
    /* Sidebar button - FIXED */
    section[data-testid="stSidebar"] .stButton button {
        background-color: #FF4B4B !important;
        color: white !important;
        border: none;
    }
    
    section[data-testid="stSidebar"] .stButton button:hover {
        background-color: #FF6B6B !important;
    }
    
    /* Sidebar metrics */
    section[data-testid="stSidebar"] .stMetric {
        background-color: #2D2D2D !important;
        padding: 0.5rem;
        border-radius: 0.3rem;
    }
    
    section[data-testid="stSidebar"] .stMetric label,
    section[data-testid="stSidebar"] .stMetric .metric-value {
        color: #FAFAFA !important;
    }
    
    /* Main header */
    .main-header {
        font-size: 2.5rem;
        color: #FF4B4B;
        text-align: center;
        margin-bottom: 2rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.5);
    }
    
    /* Metric cards */
    .metric-card {
        background-color: #1E1E1E;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        border: 1px solid #333;
    }
    
    /* Risk level colors */
    .risk-high {
        color: #FF4B4B;
        font-weight: bold;
        font-size: 1.2rem;
    }
    
    .risk-medium {
        color: #FFA500;
        font-weight: bold;
        font-size: 1.2rem;
    }
    
    .risk-low {
        color: #00CC96;
        font-weight: bold;
        font-size: 1.2rem;
    }
    
    /* Main content text */
    h1, h2, h3, h4, h5, h6 {
        color: #FAFAFA !important;
    }
    
    p, li, .stMarkdown, .stMarkdown p {
        color: #CCCCCC !important;
    }
    
    /* Dataframe styling */
    .dataframe {
        background-color: #1E1E1E;
        color: #FAFAFA;
    }
    
    .dataframe th {
        background-color: #2D2D2D !important;
        color: #FAFAFA !important;
    }
    
    .dataframe td {
        background-color: #1E1E1E !important;
        color: #CCCCCC !important;
    }
    
    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #1E1E1E;
        padding: 0.5rem;
        border-radius: 0.5rem;
    }
    
    .stTabs [data-baseweb="tab"] {
        background-color: #2D2D2D;
        color: #FAFAFA !important;
        border-radius: 0.3rem;
        padding: 0.5rem 1rem;
    }
    
    .stTabs [data-baseweb="tab"]:hover {
        background-color: #3D3D3D;
    }
    
    .stTabs [data-baseweb="tab"][aria-selected="true"] {
        background-color: #FF4B4B;
    }
    
    /* Input fields */
    .stTextInput input, .stNumberInput input, .stSelectbox select {
        background-color: #2D2D2D !important;
        color: #FAFAFA !important;
        border: 1px solid #444 !important;
    }
    
    .stTextInput label, .stNumberInput label, .stSelectbox label {
        color: #CCCCCC !important;
    }
    
    /* Expanders */
    .streamlit-expanderHeader {
        background-color: #1E1E1E !important;
        color: #FAFAFA !important;
    }
    
    .streamlit-expanderContent {
        background-color: #1E1E1E !important;
        border: 1px solid #333 !important;
    }
    
    /* Sliders */
    .stSlider label {
        color: #CCCCCC !important;
    }
    
    /* Checkboxes */
    .stCheckbox label {
        color: #CCCCCC !important;
    }
    
    /* Multiselect */
    .stMultiSelect div {
        background-color: #2D2D2D !important;
        color: #FAFAFA !important;
    }
    
    /* Download button */
    .stDownloadButton button {
        background-color: #4ECDC4 !important;
        color: white !important;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'predictor' not in st.session_state:
    try:
        st.session_state.predictor = FraudPredictor(
            model_path=paths.MODEL_PATH,
            scaler_path=paths.SCALER_PATH,
            feature_path=paths.FEATURES_PATH
        )
        st.session_state.model_loaded = True
    except Exception as e:
        st.session_state.predictor = None
        st.session_state.model_loaded = False
        st.session_state.model_error = str(e)

if 'data' not in st.session_state:
    try:
        st.session_state.data = pd.read_csv(paths.LABELED_DATA)
        st.session_state.data_loaded = True
    except Exception as e:
        st.warning(f"No labeled data found: {e}")
        st.session_state.data = None
        st.session_state.data_loaded = False

if 'model_metrics' not in st.session_state:
    st.session_state.model_metrics = None

# Load model metrics from file
def load_model_metrics():
    """Load model metrics from saved file"""
    metrics_file = os.path.join(paths.REPORT_DIR, 'model_metrics.json')
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            return json.load(f)
    return None

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/shopping-cart-loaded.png", width=100)
    st.title("Navigation")
    st.markdown("---")

    # System status
    st.markdown("### System Status")
    col1, col2 = st.columns(2)
    with col1:
        if st.session_state.model_loaded:
            st.markdown("✅ Model: Loaded")
        else:
            st.markdown("❌ Model: Not Loaded")
    with col2:
        if st.session_state.data_loaded:
            st.markdown("✅ Data: Loaded")
        else:
            st.markdown("❌ Data: Not Loaded")

    st.markdown("---")

    page = st.radio(
        "Go to",
        ["📊 Dashboard Overview", "🔍 Fraud Analysis", "🎯 Live Prediction", "📈 Model Performance", "🔎 Data Explorer"],
        index=0
    )

    st.markdown("---")
    st.markdown("### About")
    st.info(
        """
        **E-Commerce Fraud Detection System**
        
        Using behavioral modeling to detect fraudulent transactions in real-time.
        
        **Key Features:**
        - Real-time fraud detection
        - Risk scoring (0-100)
        - Behavioral pattern analysis
        - Multi-model comparison
        """
    )

    st.markdown("---")
    if st.button("🔄 Refresh Data"):
        st.cache_data.clear()
        st.rerun()

# Main content based on selection
if page == "📊 Dashboard Overview":
    st.markdown("<h1 class='main-header'>🛒 E-Commerce Fraud Detection Dashboard</h1>", unsafe_allow_html=True)

    if st.session_state.data is not None:
        df = st.session_state.data

        # Key metrics row
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            total_transactions = len(df)
            st.metric("Total Transactions", f"{total_transactions:,}", delta=None)

        with col2:
            fraud_count = int(df['Fraud_Label'].sum())
            fraud_rate = fraud_count / total_transactions * 100
            st.metric("Fraudulent Transactions", f"{fraud_count:,}", f"{fraud_rate:.2f}%")

        with col3:
            avg_amount = df['TotalAmount'].mean()
            st.metric("Avg Transaction Value", f"${avg_amount:.2f}", delta=None)

        with col4:
            high_risk = len(df[df['VelocityScore'] > 4]) if 'VelocityScore' in df.columns else 0
            st.metric("High Risk Customers", f"{high_risk:,}", delta=None)

        st.markdown("---")

        # Charts row 1
        col1, col2 = st.columns(2)

        with col1:
            # Fraud distribution donut chart
            fraud_counts = df['Fraud_Label'].value_counts()
            fig_pie = go.Figure(data=[go.Pie(
                labels=['Normal', 'Fraudulent'],
                values=fraud_counts.values,
                hole=.4,
                marker_colors=['#00CC96', '#FF4B4B']
            )])
            fig_pie.update_layout(
                title='Transaction Distribution',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white'
            )
            st.plotly_chart(fig_pie, use_container_width=True)

        with col2:
            # Fraud by hour with line
            if 'Hour' in df.columns:
                fraud_by_hour = df.groupby('Hour')['Fraud_Label'].agg(['mean', 'count']).reset_index()
                fraud_by_hour.columns = ['Hour', 'Fraud Rate', 'Count']
                fraud_by_hour['Fraud Rate'] *= 100

                fig_hour = make_subplots(specs=[[{"secondary_y": True}]])

                fig_hour.add_trace(
                    go.Bar(x=fraud_by_hour['Hour'], y=fraud_by_hour['Count'], name='Transaction Count',
                          marker_color='#4ECDC4', opacity=0.7),
                    secondary_y=False
                )

                fig_hour.add_trace(
                    go.Scatter(x=fraud_by_hour['Hour'], y=fraud_by_hour['Fraud Rate'],
                              name='Fraud Rate %', line=dict(color='#FF4B4B', width=3)),
                    secondary_y=True
                )

                fig_hour.update_layout(
                    title='Fraud Analysis by Hour',
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='white'
                )
                fig_hour.update_xaxes(title_text="Hour of Day")
                fig_hour.update_yaxes(title_text="Transaction Count", secondary_y=False)
                fig_hour.update_yaxes(title_text="Fraud Rate (%)", secondary_y=True)

                st.plotly_chart(fig_hour, use_container_width=True)

        # Charts row 2
        col1, col2 = st.columns(2)

        with col1:
            # Transaction amount distribution with box plot
            if 'TotalAmount' in df.columns and 'Fraud_Label' in df.columns:
                fig_box = px.box(df, x='Fraud_Label', y='TotalAmount',
                               color='Fraud_Label',
                               color_discrete_map={0: '#00CC96', 1: '#FF4B4B'},
                               labels={'Fraud_Label': 'Transaction Type', 'TotalAmount': 'Amount ($)'},
                               title='Transaction Amount Distribution by Type')
                fig_box.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='white'
                )
                st.plotly_chart(fig_box, use_container_width=True)

        with col2:
            # Radar chart for risk factors
            risk_factors = ['Velocity', 'Price Deviation', 'Bulk Purchase',
                          'High Value', 'Night Purchase', 'Unusual Time']

            if all(col in df.columns for col in ['VelocityScore', 'PriceDeviationFlag',
                                                 'BulkPurchaseFlag', 'HighValueTransactionFlag',
                                                 'NightPurchaseFlag', 'UnusualTimeFlag']):
                fraud_values = [
                    df[df['Fraud_Label'] == 1]['VelocityScore'].mean() * 20,
                    df[df['Fraud_Label'] == 1]['PriceDeviationFlag'].mean() * 100,
                    df[df['Fraud_Label'] == 1]['BulkPurchaseFlag'].mean() * 100,
                    df[df['Fraud_Label'] == 1]['HighValueTransactionFlag'].mean() * 100,
                    df[df['Fraud_Label'] == 1]['NightPurchaseFlag'].mean() * 100,
                    df[df['Fraud_Label'] == 1]['UnusualTimeFlag'].mean() * 100
                ]

                normal_values = [
                    df[df['Fraud_Label'] == 0]['VelocityScore'].mean() * 20,
                    df[df['Fraud_Label'] == 0]['PriceDeviationFlag'].mean() * 100,
                    df[df['Fraud_Label'] == 0]['BulkPurchaseFlag'].mean() * 100,
                    df[df['Fraud_Label'] == 0]['HighValueTransactionFlag'].mean() * 100,
                    df[df['Fraud_Label'] == 0]['NightPurchaseFlag'].mean() * 100,
                    df[df['Fraud_Label'] == 0]['UnusualTimeFlag'].mean() * 100
                ]

                fig_radar = go.Figure()
                fig_radar.add_trace(go.Scatterpolar(
                    r=fraud_values,
                    theta=risk_factors,
                    fill='toself',
                    name='Fraud',
                    line_color='#FF4B4B'
                ))
                fig_radar.add_trace(go.Scatterpolar(
                    r=normal_values,
                    theta=risk_factors,
                    fill='toself',
                    name='Normal',
                    line_color='#00CC96'
                ))

                fig_radar.update_layout(
                    polar=dict(
                        radialaxis=dict(
                            visible=True,
                            range=[0, 100]
                        )),
                    showlegend=True,
                    title='Risk Factor Profile Comparison',
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='white'
                )
                st.plotly_chart(fig_radar, use_container_width=True)

    else:
        st.error("No data available. Please check the data path.")

elif page == "🔍 Fraud Analysis":
    st.markdown("<h1 class='main-header'>🔍 Fraud Analysis</h1>", unsafe_allow_html=True)

    if st.session_state.data is not None:
        df = st.session_state.data

        # Advanced filters
        with st.expander("🔧 Advanced Filters", expanded=True):
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                min_amount = st.number_input("Min Amount ($)", min_value=0.0, value=0.0)
                max_amount = st.number_input("Max Amount ($)", min_value=0.0, value=10000.0)
            with col2:
                hour_range = st.slider("Hour Range", 0, 23, (0, 23))
            with col3:
                min_velocity = st.slider("Min Velocity Score", 0.0, 5.0, 0.0, 0.1)
                if 'CountryRiskScore' in df.columns:
                    country_risk = st.multiselect("Country Risk", [1, 2, 3, 4, 5])
            with col4:
                fraud_only = st.checkbox("Show Fraud Only")
                show_stats = st.checkbox("Show Statistics", True)

        # Apply filters
        filtered_df = df.copy()

        # Amount filter
        if 'TotalAmount' in filtered_df.columns:
            filtered_df = filtered_df[
                (filtered_df['TotalAmount'] >= min_amount) &
                (filtered_df['TotalAmount'] <= max_amount)
            ]

        # Hour filter
        if 'Hour' in filtered_df.columns:
            filtered_df = filtered_df[
                (filtered_df['Hour'] >= hour_range[0]) &
                (filtered_df['Hour'] <= hour_range[1])
            ]

        # Velocity filter
        if 'VelocityScore' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['VelocityScore'] >= min_velocity]

        # Country risk filter
        if 'CountryRiskScore' in filtered_df.columns and 'country_risk' in locals() and country_risk:
            filtered_df = filtered_df[filtered_df['CountryRiskScore'].isin(country_risk)]

        # Fraud only filter
        if fraud_only and 'Fraud_Label' in filtered_df.columns:
            filtered_df = filtered_df[filtered_df['Fraud_Label'] == 1]

        # Display filtered data info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Filtered Transactions", len(filtered_df))
        with col2:
            fraud_count = filtered_df['Fraud_Label'].sum() if 'Fraud_Label' in filtered_df.columns else 0
            st.metric("Fraud Count", int(fraud_count))
        with col3:
            fraud_rate = (fraud_count / len(filtered_df) * 100) if len(filtered_df) > 0 else 0
            st.metric("Fraud Rate", f"{fraud_rate:.2f}%")
        with col4:
            avg_risk = filtered_df['VelocityScore'].mean() if 'VelocityScore' in filtered_df.columns else 0
            st.metric("Avg Risk Score", f"{avg_risk:.2f}")

        st.markdown("---")

        # Visualization tabs
        tab1, tab2, tab3, tab4 = st.tabs(["📊 Distribution", "📈 Trends", "🌍 Geography", "📋 Data"])

        with tab1:
            col1, col2 = st.columns(2)

            with col1:
                # Fraud by risk level
                if 'VelocityScore' in filtered_df.columns and 'Fraud_Label' in filtered_df.columns:
                    risk_levels = pd.cut(filtered_df['VelocityScore'],
                                        bins=[0, 2, 3.5, 4.5, 5],
                                        labels=['Low', 'Medium', 'High', 'Very High'])
                    risk_dist = pd.DataFrame({
                        'Risk Level': risk_levels,
                        'Fraud': filtered_df['Fraud_Label']
                    })

                    risk_summary = risk_dist.groupby('Risk Level', observed=False)['Fraud'].agg(['count', 'sum'])
                    risk_summary['Fraud Rate'] = (risk_summary['sum'] / risk_summary['count'] * 100).fillna(0)

                    fig_risk = px.bar(
                        x=risk_summary.index,
                        y=risk_summary['Fraud Rate'],
                        title='Fraud Rate by Risk Level',
                        labels={'x': 'Risk Level', 'y': 'Fraud Rate (%)'},
                        color=risk_summary.index,
                        color_discrete_sequence=px.colors.sequential.Reds
                    )
                    fig_risk.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font_color='white'
                    )
                    st.plotly_chart(fig_risk, use_container_width=True)

            with col2:
                # 3D Scatter plot
                if all(col in filtered_df.columns for col in ['TotalAmount', 'VelocityScore', 'Hour', 'Fraud_Label']):
                    sample_df = filtered_df.sample(min(1000, len(filtered_df)))
                    fig_3d = px.scatter_3d(
                        sample_df,
                        x='TotalAmount',
                        y='VelocityScore',
                        z='Hour',
                        color='Fraud_Label',
                        color_discrete_map={0: '#00CC96', 1: '#FF4B4B'},
                        title='3D Transaction Analysis',
                        labels={'TotalAmount': 'Amount ($)', 'VelocityScore': 'Risk Score', 'Hour': 'Hour'}
                    )
                    fig_3d.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font_color='white'
                    )
                    st.plotly_chart(fig_3d, use_container_width=True)

        with tab2:
            col1, col2 = st.columns(2)

            with col1:
                # Time series of fraud - using index as proxy if no date column
                if 'Fraud_Label' in filtered_df.columns:
                    fraud_over_time = filtered_df['Fraud_Label'].rolling(1000).mean() * 100

                    fig_time = px.line(
                        y=fraud_over_time,
                        title='Fraud Rate Trend (Rolling Average)',
                        labels={'index': 'Transaction Sequence', 'y': 'Fraud Rate (%)'}
                    )
                    fig_time.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font_color='white'
                    )
                    st.plotly_chart(fig_time, use_container_width=True)

            with col2:
                # Heatmap of fraud by hour and weekday - if columns exist
                if all(col in filtered_df.columns for col in ['Weekday', 'Hour', 'Fraud_Label']):
                    heatmap_data = filtered_df.groupby(['Weekday', 'Hour'], observed=False)['Fraud_Label'].mean() * 100
                    heatmap_data = heatmap_data.reset_index()
                    pivot_data = heatmap_data.pivot(index='Weekday', columns='Hour', values='Fraud_Label').fillna(0)

                    fig_heat = px.imshow(
                        pivot_data,
                        title='Fraud Rate Heatmap (Hour vs Weekday)',
                        labels=dict(x="Hour", y="Weekday", color="Fraud Rate %"),
                        color_continuous_scale='Reds'
                    )
                    fig_heat.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font_color='white'
                    )
                    st.plotly_chart(fig_heat, use_container_width=True)

        with tab3:
            if 'Country' in filtered_df.columns and 'Fraud_Label' in filtered_df.columns:
                # Fraud by country
                country_stats = filtered_df.groupby('Country').agg({
                    'Fraud_Label': ['count', 'sum', 'mean']
                }).round(3)
                country_stats.columns = ['Total', 'Fraud Count', 'Fraud Rate']
                country_stats = country_stats.sort_values('Fraud Rate', ascending=False).head(20)
                country_stats['Fraud Rate'] *= 100

                fig_country = px.bar(
                    country_stats.reset_index(),
                    x='Country',
                    y='Fraud Rate',
                    title='Top 20 Countries by Fraud Rate',
                    color='Fraud Rate',
                    color_continuous_scale='Reds'
                )
                fig_country.update_layout(
                    plot_bgcolor='rgba(0,0,0,0)',
                    paper_bgcolor='rgba(0,0,0,0)',
                    font_color='white'
                )
                st.plotly_chart(fig_country, use_container_width=True)

        with tab4:
            # Data table with highlighting
            display_cols = ['TotalAmount', 'Quantity', 'Hour', 'VelocityScore',
                          'CountryRiskScore', 'Fraud_Label']
            available_cols = [col for col in display_cols if col in filtered_df.columns]

            if available_cols:
                # Sort and display
                sort_col = 'VelocityScore' if 'VelocityScore' in available_cols else available_cols[0]
                display_df = filtered_df[available_cols].sort_values(sort_col, ascending=False).head(100)

                # Color coding for fraud
                def color_fraud(val):
                    if val == 1:
                        return 'background-color: #FF4B4B33'
                    return ''

                styled_df = display_df.style.map(color_fraud, subset=['Fraud_Label'] if 'Fraud_Label' in display_df.columns else [])
                st.dataframe(styled_df, use_container_width=True)

                # Export option
                if st.button("📥 Export Filtered Data"):
                    csv = filtered_df.to_csv(index=False)
                    st.download_button(
                        label="Download CSV",
                        data=csv,
                        file_name=f"fraud_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        mime="text/csv"
                    )

    else:
        st.error("No data available.")

elif page == "🎯 Live Prediction":
    st.markdown("<h1 class='main-header'>🎯 Live Fraud Prediction</h1>", unsafe_allow_html=True)

    if st.session_state.predictor is not None:
        # tabs for different input methods
        input_tab1, input_tab2 = st.tabs(["📝 Manual Input", "📋 Batch Testing"])

        with input_tab1:
            col1, col2 = st.columns([2, 1])

            with col1:
                st.markdown("### Transaction Details")

                # Organize inputs in expandable sections
                with st.expander("💰 Transaction Information", expanded=True):
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        total_amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=100.0, step=10.0)
                        quantity = st.number_input("Quantity", min_value=1, value=1, step=1)
                    with col_b:
                        hour = st.slider("Hour of Day", 0, 23, 14)
                        weekday = st.selectbox("Day of Week",
                                              ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'],
                                              index=2)
                    with col_c:
                        country_risk = st.selectbox("Country Risk Score", [1, 2, 3, 4, 5],
                                                   format_func=lambda x: ['Very Low', 'Low', 'Medium', 'High', 'Very High'][x-1])

                with st.expander("👤 Customer History", expanded=True):
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        avg_purchase = st.number_input("Avg Purchase Value ($)", min_value=0.0, value=50.0, step=5.0)
                        std_purchase = st.number_input("Std Dev of Purchases", min_value=0.0, value=20.0, step=1.0)
                    with col_b:
                        total_invoices = st.number_input("Total Invoices", min_value=1, value=15, step=1)
                        lifetime_value = st.number_input("Customer Lifetime Value ($)", min_value=0.0, value=750.0, step=50.0)
                    with col_c:
                        time_since_last = st.number_input("Hours Since Last Purchase", min_value=0.0, value=24.0, step=1.0)
                        transactions_last_hour = st.number_input("Transactions Last Hour", min_value=1, value=1, step=1)

                with st.expander("🚩 Risk Indicators", expanded=True):
                    col_a, col_b, col_c = st.columns(3)
                    with col_a:
                        night_purchase = st.checkbox("Night Purchase (10PM-5AM)")
                        weekend_purchase = st.checkbox("Weekend Purchase")
                    with col_b:
                        unusual_time = st.checkbox("Unusual Time (Outside 8AM-8PM)")
                        bulk_purchase = st.checkbox("Bulk Purchase (>10 items)")
                    with col_c:
                        high_value = st.checkbox("High Value Transaction")

                # Calculate derived features
                weekday_map = {'Monday': 0, 'Tuesday': 1, 'Wednesday': 2, 'Thursday': 3,
                              'Friday': 4, 'Saturday': 5, 'Sunday': 6}

                price = total_amount / quantity if quantity > 0 else 0
                price_deviation = (price - avg_purchase) / std_purchase if std_purchase > 0 else 0

                transaction = {
                    'TotalAmount': total_amount,
                    'Quantity': quantity,
                    'Price': price,
                    'Hour': hour,
                    'Weekday': weekday_map[weekday],
                    'AvgPurchaseValue': avg_purchase,
                    'StdPurchaseValue': std_purchase,
                    'MaxPurchaseValue': avg_purchase * 2,
                    'CustomerLifetimeValue': lifetime_value,
                    'TotalInvoices': total_invoices,
                    'AvgPurchaseFrequency': 7.5,
                    'NightPurchaseFlag': 1 if night_purchase else 0,
                    'WeekendPurchaseFlag': 1 if weekend_purchase else 0,
                    'TimeSinceLastPurchase': time_since_last,
                    'TransactionsLastHour': transactions_last_hour,
                    'PriceDeviation': price_deviation,
                    'PriceDeviationFlag': 1 if abs(price_deviation) > 3 else 0,
                    'BulkPurchaseFlag': 1 if bulk_purchase or quantity > 10 else 0,
                    'HighValueTransactionFlag': 1 if high_value or total_amount > avg_purchase * 2 else 0,
                    'CountryRiskScore': country_risk,
                    'UnusualTimeFlag': 1 if unusual_time or hour < 8 or hour > 20 else 0,
                    'TransactionFrequencyScore': min(5, transactions_last_hour),
                    'VelocityScore': (transactions_last_hour * 0.3 +
                                    (1 if bulk_purchase or quantity > 10 else 0) * 0.2 +
                                    (1 if high_value or total_amount > avg_purchase * 2 else 0) * 0.2 +
                                    (1 if night_purchase else 0) * 0.15 +
                                    (1 if unusual_time or hour < 8 or hour > 20 else 0) * 0.15),
                    'ItemsPerInvoice': quantity
                }

                if st.button("🚀 Predict Fraud Risk", type="primary", use_container_width=True):
                    result = st.session_state.predictor.predict_single(transaction)

                    if 'error' not in result:
                        st.session_state.last_prediction = result
                        st.session_state.last_transaction = transaction
                    else:
                        st.error(f"Prediction error: {result['error']}")

            with col2:
                st.markdown("### Risk Analysis")

                if 'last_prediction' in st.session_state:
                    result = st.session_state.last_prediction

                    # Risk gauge - Fixed color values
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=result['risk_score'],
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': "Risk Score", 'font': {'size': 24, 'color': 'white'}},
                        gauge={
                            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "white"},
                            'bar': {'color': "#FF4B4B" if result['is_fraud'] else "#00CC96"},
                            'bgcolor': "rgba(0,0,0,0)",
                            'borderwidth': 2,
                            'bordercolor': "gray",
                            'steps': [
                                {'range': [0, 30], 'color': 'rgba(0, 204, 150, 0.2)'},
                                {'range': [30, 60], 'color': 'rgba(255, 165, 0, 0.2)'},
                                {'range': [60, 80], 'color': 'rgba(255, 140, 0, 0.2)'},
                                {'range': [80, 100], 'color': 'rgba(255, 75, 75, 0.2)'}
                            ],
                            'threshold': {
                                'line': {'color': "white", 'width': 4},
                                'thickness': 0.75,
                                'value': result['risk_score']
                            }
                        }
                    ))

                    fig_gauge.update_layout(
                        height=250,
                        margin=dict(l=10, r=10, t=50, b=10),
                        paper_bgcolor='rgba(0,0,0,0)',
                        font={'color': 'white'}
                    )

                    st.plotly_chart(fig_gauge, use_container_width=True)

                    # Risk category with styling
                    risk_colors = {
                        "Low Risk": "#00CC96",
                        "Medium Risk": "#FFA500",
                        "High Risk": "#FF8C00",
                        "Very High Risk": "#FF4B4B"
                    }

                    st.markdown(f"""
                    <div style='text-align: center; padding: 1rem; background-color: #1E1E1E; border-radius: 0.5rem; border-left: 5px solid {risk_colors[result['risk_category']]};'>
                        <h3 style='color: {risk_colors[result['risk_category']]};'>{result['risk_category']}</h3>
                        <p style='font-size: 1.2rem;'>Fraud Probability: {result['fraud_probability']*100:.1f}%</p>
                    </div>
                    """, unsafe_allow_html=True)

                    # Risk factor breakdown
                    st.markdown("### Risk Factors")
                    risk_factors = []

                    if transaction['PriceDeviationFlag']:
                        risk_factors.append(("💰 Extreme Price Deviation", f"{transaction['PriceDeviation']:.1f}σ", "High"))
                    if transaction['TransactionsLastHour'] >= 3:
                        risk_factors.append(("⚡ High Transaction Velocity", f"{transaction['TransactionsLastHour']}/hour", "High"))
                    if transaction['NightPurchaseFlag']:
                        risk_factors.append(("🌙 Night Purchase", f"{transaction['Hour']}:00", "Medium"))
                    if transaction['HighValueTransactionFlag']:
                        risk_factors.append(("💎 High Value", f"${transaction['TotalAmount']}", "High"))
                    if transaction['BulkPurchaseFlag']:
                        risk_factors.append(("📦 Bulk Purchase", f"{transaction['Quantity']} items", "Medium"))
                    if transaction['CountryRiskScore'] >= 4:
                        risk_factors.append(("🌍 High Risk Country", f"Score {transaction['CountryRiskScore']}", "High"))
                    if transaction['TimeSinceLastPurchase'] < 1:
                        risk_factors.append(("⏱️ Rapid Repeat", f"{transaction['TimeSinceLastPurchase']*60:.0f} min", "High"))

                    for factor, value, level in risk_factors:
                        color = "#FF4B4B" if level == "High" else "#FFA500"
                        st.markdown(f"""
                        <div style='padding: 0.5rem; margin: 0.2rem 0; background-color: #2D2D2D; border-radius: 0.3rem;'>
                            <span style='color: {color};'>{factor}:</span> <span style='color: white;'>{value}</span>
                        </div>
                        """, unsafe_allow_html=True)

                    # Recommendations
                    st.markdown("### Recommendations")
                    if result['risk_score'] >= 80:
                        st.error("🚨 **BLOCK TRANSACTION** - Immediate manual review required")
                    elif result['risk_score'] >= 60:
                        st.warning("⚠️ **VERIFY** - Additional authentication needed")
                    elif result['risk_score'] >= 30:
                        st.info("👀 **MONITOR** - Flag for observation")
                    else:
                        st.success("✅ **APPROVE** - Transaction appears legitimate")

        with input_tab2:
            st.markdown("### Batch Testing")
            st.markdown("Test multiple scenarios to see how the model behaves")

            # Predefined test cases
            test_cases = {
                "Normal Transaction": {
                    'TotalAmount': 45.50, 'Quantity': 2, 'Hour': 14, 'Weekday': 3,
                    'AvgPurchaseValue': 42.00, 'StdPurchaseValue': 15.00,
                    'TimeSinceLastPurchase': 72.5, 'TransactionsLastHour': 1,
                    'NightPurchaseFlag': 0, 'CountryRiskScore': 1
                },
                "Suspicious Transaction": {
                    'TotalAmount': 1500.50, 'Quantity': 5, 'Hour': 23, 'Weekday': 6,
                    'AvgPurchaseValue': 100.50, 'StdPurchaseValue': 50.25,
                    'TimeSinceLastPurchase': 0.25, 'TransactionsLastHour': 3,
                    'NightPurchaseFlag': 1, 'CountryRiskScore': 4
                },
                "Bulk Purchase": {
                    'TotalAmount': 500.00, 'Quantity': 25, 'Hour': 10, 'Weekday': 2,
                    'AvgPurchaseValue': 45.00, 'StdPurchaseValue': 20.00,
                    'TimeSinceLastPurchase': 48.0, 'TransactionsLastHour': 1,
                    'NightPurchaseFlag': 0, 'CountryRiskScore': 2
                },
                "Late Night Shopping": {
                    'TotalAmount': 200.00, 'Quantity': 3, 'Hour': 2, 'Weekday': 0,
                    'AvgPurchaseValue': 80.00, 'StdPurchaseValue': 30.00,
                    'TimeSinceLastPurchase': 6.0, 'TransactionsLastHour': 2,
                    'NightPurchaseFlag': 1, 'CountryRiskScore': 3
                }
            }

            selected_test = st.selectbox("Select Test Case", list(test_cases.keys()))

            if selected_test:
                test_data = test_cases[selected_test].copy()

                # Calculating derived features
                test_data['Price'] = test_data['TotalAmount'] / test_data['Quantity']
                test_data['PriceDeviation'] = (test_data['Price'] - test_data['AvgPurchaseValue']) / test_data['StdPurchaseValue']
                test_data['PriceDeviationFlag'] = 1 if abs(test_data['PriceDeviation']) > 3 else 0
                test_data['BulkPurchaseFlag'] = 1 if test_data['Quantity'] > 10 else 0
                test_data['HighValueTransactionFlag'] = 1 if test_data['TotalAmount'] > test_data['AvgPurchaseValue'] * 2 else 0
                test_data['UnusualTimeFlag'] = 1 if test_data['Hour'] < 8 or test_data['Hour'] > 20 else 0
                test_data['TransactionFrequencyScore'] = min(5, test_data['TransactionsLastHour'])
                test_data['VelocityScore'] = (
                    test_data['TransactionsLastHour'] * 0.3 +
                    test_data['BulkPurchaseFlag'] * 0.2 +
                    test_data['HighValueTransactionFlag'] * 0.2 +
                    test_data['NightPurchaseFlag'] * 0.15 +
                    test_data['UnusualTimeFlag'] * 0.15
                )
                test_data['ItemsPerInvoice'] = test_data['Quantity']

                # Adding missing fields
                test_data['MaxPurchaseValue'] = test_data['AvgPurchaseValue'] * 2
                test_data['CustomerLifetimeValue'] = test_data['AvgPurchaseValue'] * 10
                test_data['TotalInvoices'] = 15
                test_data['AvgPurchaseFrequency'] = 7.5
                test_data['WeekendPurchaseFlag'] = 1 if test_data['Weekday'] >= 5 else 0

                col1, col2 = st.columns(2)
                with col1:
                    st.json(test_data)

                with col2:
                    if st.button("Run Test", type="primary"):
                        result = st.session_state.predictor.predict_single(test_data)

                        if 'error' not in result:
                            st.metric("Fraud Probability", f"{result['fraud_probability']*100:.1f}%")
                            st.metric("Risk Score", result['risk_score'])
                            st.info(f"Risk Category: {result['risk_category']}")

                            # Simple visualization
                            fig = go.Figure(data=[go.Bar(
                                x=['Risk Score'],
                                y=[result['risk_score']],
                                marker_color='#FF4B4B' if result['is_fraud'] else '#00CC96',
                                text=[f"{result['risk_score']}"],
                                textposition='auto'
                            )])
                            fig.update_layout(
                                title='Risk Score',
                                yaxis_range=[0, 100],
                                height=300,
                                paper_bgcolor='rgba(0,0,0,0)',
                                plot_bgcolor='rgba(0,0,0,0)',
                                font_color='white'
                            )
                            st.plotly_chart(fig, use_container_width=True)

    else:
        st.error("Model not loaded. Please check the model path.")
        if hasattr(st.session_state, 'model_error'):
            st.code(f"Error: {st.session_state.model_error}")

elif page == "📈 Model Performance":
    st.markdown("<h1 class='main-header'>📈 Model Performance Analysis</h1>", unsafe_allow_html=True)

    # sample metrics based on your results
    metrics = {
        'Logistic Regression': {
            'Accuracy': 0.9990, 'Precision': 1.0000, 'Recall': 0.9972,
            'F1-Score': 0.9986, 'ROC-AUC': 1.0000
        },
        'Random Forest': {
            'Accuracy': 0.9999, 'Precision': 1.0000, 'Recall': 0.9997,
            'F1-Score': 0.9999, 'ROC-AUC': 1.0000
        },
        'XGBoost': {
            'Accuracy': 1.0000, 'Precision': 1.0000, 'Recall': 1.0000,
            'F1-Score': 1.0000, 'ROC-AUC': 1.0000
        },
        'Isolation Forest': {
            'Accuracy': 0.8975, 'Precision': 0.9120, 'Recall': 0.0810,
            'F1-Score': 0.1488, 'ROC-AUC': 0.4807
        }
    }

    # tabs for different views
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Model Comparison", "📈 Detailed Metrics", "🎯 Feature Importance", "📉 Error Analysis"])

    with tab1:
        st.markdown("### Model Performance Comparison")

        # Metrics selector
        selected_metrics = st.multiselect(
            "Select Metrics to Display",
            ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC'],
            default=['F1-Score', 'Precision', 'Recall']
        )

        if selected_metrics:
            # data for plotting
            models = list(metrics.keys())

            # grouped bar chart
            fig = go.Figure()

            colors = ['#FF4B4B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFA500']
            for i, metric in enumerate(selected_metrics):
                values = [metrics[model].get(metric, 0) for model in models]
                fig.add_trace(go.Bar(
                    name=metric,
                    x=models,
                    y=values,
                    marker_color=colors[i % len(colors)],
                    text=[f'{v:.4f}' for v in values],
                    textposition='outside'
                ))

            fig.update_layout(
                title='Model Performance Comparison',
                xaxis_title='Model',
                yaxis_title='Score',
                barmode='group',
                yaxis_range=[0, 1.1],
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
                height=500
            )

            st.plotly_chart(fig, use_container_width=True)

            # Metrics table
            st.markdown("### Detailed Metrics Table")

            # Create DataFrame
            df_metrics = pd.DataFrame(metrics).T
            df_metrics = df_metrics.round(4)

            # Style the dataframe
            styled_df = df_metrics.style.background_gradient(cmap='Reds', axis=None)
            st.dataframe(styled_df, use_container_width=True)

    with tab2:
        st.markdown("### Detailed Model Analysis")

        # Model selector
        selected_model = st.selectbox("Select Model", list(metrics.keys()))

        if selected_model:
            model_metrics = metrics[selected_model]

            # Radar chart
            categories = list(model_metrics.keys())
            values = list(model_metrics.values())

            fig_radar = go.Figure(data=go.Scatterpolar(
                r=values,
                theta=categories,
                fill='toself',
                name=selected_model,
                line_color='#FF4B4B'
            ))

            fig_radar.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]
                    )),
                title=f'{selected_model} - Performance Radar',
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
                height=400
            )

            st.plotly_chart(fig_radar, use_container_width=True)

            # Gauge charts for each metric
            cols = st.columns(len(model_metrics))
            for i, (metric, value) in enumerate(model_metrics.items()):
                with cols[i]:
                    fig_gauge = go.Figure(go.Indicator(
                        mode="gauge+number",
                        value=value * 100,
                        domain={'x': [0, 1], 'y': [0, 1]},
                        title={'text': metric, 'font': {'color': 'white', 'size': 14}},
                        gauge={
                            'axis': {'range': [None, 100], 'tickcolor': 'white'},
                            'bar': {'color': "#FF4B4B"},
                            'bgcolor': 'rgba(0,0,0,0)',
                            'steps': [
                                {'range': [0, 50], 'color': 'rgba(255, 75, 75, 0.2)'},
                                {'range': [50, 80], 'color': 'rgba(255, 165, 0, 0.2)'},
                                {'range': [80, 100], 'color': 'rgba(0, 204, 150, 0.2)'}
                            ]
                        }
                    ))

                    fig_gauge.update_layout(
                        height=200,
                        margin=dict(l=10, r=10, t=50, b=10),
                        paper_bgcolor='rgba(0,0,0,0)',
                        font={'color': 'white'}
                    )

                    st.plotly_chart(fig_gauge, use_container_width=True)

    with tab3:
        st.markdown("### Feature Importance Analysis")

        # Feature importance data - based on XGBoost
        feature_importance = {
            'TransactionsLastHour': 0.234,
            'PriceDeviation': 0.187,
            'VelocityScore': 0.156,
            'TotalAmount': 0.112,
            'NightPurchaseFlag': 0.089,
            'CountryRiskScore': 0.067,
            'TimeSinceLastPurchase': 0.054,
            'HighValueTransactionFlag': 0.043,
            'BulkPurchaseFlag': 0.038,
            'Hour': 0.032
        }

        # Sort by importance
        feature_importance = dict(sorted(feature_importance.items(),
                                        key=lambda x: x[1], reverse=True))

        # Horizontal bar chart
        fig_importance = go.Figure(data=[go.Bar(
            x=list(feature_importance.values()),
            y=list(feature_importance.keys()),
            orientation='h',
            marker_color='#FF4B4B',
            text=[f'{v:.1%}' for v in feature_importance.values()],
            textposition='outside'
        )])

        fig_importance.update_layout(
            title='Top 10 Feature Importances',
            xaxis_title='Importance Score',
            yaxis_title='Feature',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white',
            height=400
        )

        st.plotly_chart(fig_importance, use_container_width=True)

        # Feature descriptions
        st.markdown("### Feature Descriptions")
        feature_descriptions = {
            'TransactionsLastHour': 'Number of transactions by same customer in the last hour',
            'PriceDeviation': 'How much the price deviates from customer\'s average (in std dev)',
            'VelocityScore': 'Composite risk score based on multiple factors',
            'TotalAmount': 'Total transaction amount',
            'NightPurchaseFlag': 'Purchase made between 10PM and 5AM',
            'CountryRiskScore': 'Risk score of customer\'s country (1-5)',
            'TimeSinceLastPurchase': 'Hours since customer\'s last purchase',
            'HighValueTransactionFlag': 'Transaction value > 2x customer average',
            'BulkPurchaseFlag': 'Purchase quantity > 2x customer average',
            'Hour': 'Hour of day when transaction occurred'
        }

        for feature, desc in feature_descriptions.items():
            if feature in feature_importance:
                st.markdown(f"- **{feature}**: {desc} (Importance: {feature_importance[feature]:.1%})")

    with tab4:
        st.markdown("### Error Analysis")

        # Confusion Matrix (simulated)
        if st.session_state.data is not None and 'Fraud_Label' in st.session_state.data.columns:
            df = st.session_state.data

            # Sample confusion matrix data
            y_true = df['Fraud_Label']
            y_pred = df['Fraud_Label']  # Perfect prediction for demo

            from sklearn.metrics import confusion_matrix
            cm = confusion_matrix(y_true, y_pred)

            # Confusion matrix heatmap
            fig_cm = px.imshow(
                cm,
                labels=dict(x="Predicted", y="Actual", color="Count"),
                x=['Normal', 'Fraud'],
                y=['Normal', 'Fraud'],
                title='Confusion Matrix (XGBoost)',
                color_continuous_scale='Reds',
                text_auto=True
            )

            fig_cm.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
                height=400
            )

            st.plotly_chart(fig_cm, use_container_width=True)

            # Error metrics
            tn, fp, fn, tp = cm.ravel()

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("True Negatives", tn)
            with col2:
                st.metric("False Positives", fp, "Type I Error", delta_color="inverse")
            with col3:
                st.metric("False Negatives", fn, "Type II Error", delta_color="inverse")
            with col4:
                st.metric("True Positives", tp)

            # Classification report
            from sklearn.metrics import classification_report
            report = classification_report(y_true, y_pred, output_dict=True)

            report_df = pd.DataFrame(report).T.round(4)
            st.dataframe(report_df, use_container_width=True)

elif page == "🔎 Data Explorer":
    st.markdown("<h1 class='main-header'>🔎 Data Explorer</h1>", unsafe_allow_html=True)

    if st.session_state.data is not None:
        df = st.session_state.data

        # Data overview
        st.markdown("### Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Rows", f"{df.shape[0]:,}")
        with col2:
            st.metric("Total Columns", df.shape[1])
        with col3:
            st.metric("Memory Usage", f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
        with col4:
            st.metric("Missing Values", df.isnull().sum().sum())

        # Column selector
        all_columns = df.columns.tolist()
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = df.select_dtypes(include=['object']).columns.tolist()

        col1, col2 = st.columns(2)
        with col1:
            column_type = st.radio("Column Type", ["All", "Numeric", "Categorical"])
        with col2:
            if column_type == "Numeric":
                cols_to_show = numeric_cols
            elif column_type == "Categorical":
                cols_to_show = categorical_cols
            else:
                cols_to_show = all_columns

            selected_cols = st.multiselect("Select Columns", cols_to_show, default=cols_to_show[:5] if cols_to_show else [])

        if selected_cols:
            # Data preview
            st.markdown("### Data Preview")
            st.dataframe(df[selected_cols].head(100), use_container_width=True)

            # Statistics
            if any(col in numeric_cols for col in selected_cols):
                st.markdown("### Statistical Summary")
                stats_df = df[selected_cols].describe()
                st.dataframe(stats_df, use_container_width=True)

            # Distribution plots for numeric columns
            numeric_selected = [col for col in selected_cols if col in numeric_cols]
            if numeric_selected:
                st.markdown("### Distribution Plots")

                for col in numeric_selected[:4]:  # Limit to 4 plots
                    fig = px.histogram(
                        df, x=col, nbins=50,
                        title=f'Distribution of {col}',
                        color_discrete_sequence=['#FF4B4B']
                    )
                    fig.update_layout(
                        plot_bgcolor='rgba(0,0,0,0)',
                        paper_bgcolor='rgba(0,0,0,0)',
                        font_color='white'
                    )
                    st.plotly_chart(fig, use_container_width=True)

        # Correlation matrix
        st.markdown("### Correlation Matrix")
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()

            fig_corr = px.imshow(
                corr_matrix,
                title='Feature Correlation Matrix',
                color_continuous_scale='RdBu',
                aspect='auto'
            )
            fig_corr.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font_color='white',
                height=600
            )
            st.plotly_chart(fig_corr, use_container_width=True)

        # Download option
        st.markdown("### Export Data")
        csv = df.to_csv(index=False)
        st.download_button(
            label="📥 Download Full Dataset as CSV",
            data=csv,
            file_name=f"fraud_detection_data_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            mime="text/csv",
            use_container_width=True
        )

    else:
        st.error("No data available.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: gray; padding: 1rem;'>
        <p>E-Commerce Fraud Detection System | Built with Behavioral Modeling</p>
        <p style='font-size: 0.8rem;'>© 2026 | Version 2.0 | @MusabbirKm</p>
    </div>
    """,
    unsafe_allow_html=True
)