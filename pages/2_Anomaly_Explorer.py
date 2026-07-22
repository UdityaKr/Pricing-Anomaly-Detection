import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Anomaly Explorer", layout="wide")

st.title("🚨 Anomaly Explorer")

@st.cache_data
def load_data():
    return pd.read_csv("data/processed/final_dataset.csv")

df = load_data()

anomalies = df[df["ml_anomaly"] == 1]

st.metric("Detected ML Anomalies", len(anomalies))

st.markdown("---")

fig = px.histogram(
    anomalies,
    x="product_category_name",
    title="Anomalies by Category",
    color="product_category_name"
)

st.plotly_chart(fig, use_container_width=True)

fig = px.scatter(
    anomalies,
    x="unit_price",
    y="price_gap",
    color="product_category_name",
    hover_data=["product_id"]
)

st.plotly_chart(fig, use_container_width=True)

st.dataframe(anomalies, use_container_width=True)