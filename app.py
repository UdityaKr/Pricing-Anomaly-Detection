import streamlit as st

st.set_page_config(
    page_title="Pricing Anomaly Detection",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Pricing Anomaly Detection")

st.markdown("---")

st.markdown(
"""
Welcome to the Pricing Anomaly Detection Dashboard.

### Features

- Dataset Explorer
- ML Anomaly Detection
- Model Comparison
- PCA Visualization
- Download Reports

Use the left sidebar to navigate between pages.
"""
)

st.info(
    "This application demonstrates a complete end-to-end anomaly detection pipeline."
)

st.markdown("---")

col1, col2, col3 = st.columns(3)

col1.metric(
    "Models",
    "4"
)

col2.metric(
    "Detection Methods",
    "7"
)

col3.metric(
    "Project",
    "Production Ready"
)