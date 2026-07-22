import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(page_title="Model Comparison", layout="wide")

st.title("📈 Model Comparison")

@st.cache_data
def load_data():
    return pd.read_csv("data/processed/final_dataset.csv")

df = load_data()

summary = {
    "Model": [
        "Isolation Forest",
        "LOF",
        "DBSCAN",
        "One-Class SVM",
        "Consensus"
    ],
    "Anomalies": [
        df["iforest_anomaly"].sum(),
        df["lof_anomaly"].sum(),
        df["dbscan_anomaly"].sum(),
        df["ocsvm_anomaly"].sum(),
        df["ml_anomaly"].sum()
    ]
}

summary = pd.DataFrame(summary)

fig = px.bar(
    summary,
    x="Model",
    y="Anomalies",
    color="Model",
    title="Model Comparison"
)

st.plotly_chart(fig, use_container_width=True)

pie = px.pie(
    summary,
    values="Anomalies",
    names="Model"
)

st.plotly_chart(pie, use_container_width=True)

st.dataframe(summary, use_container_width=True)