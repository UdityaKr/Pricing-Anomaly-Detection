import streamlit as st
import pandas as pd

from src.prediction import PredictionPipeline

st.set_page_config(
    page_title="Predict New Data",
    layout="wide"
)

st.title("🧠 Predict Pricing Anomalies")

st.write(
    "Upload a CSV file containing pricing records."
)

uploaded = st.file_uploader(
    "Choose CSV",
    type=["csv"]
)

if uploaded:

    df = pd.read_csv(uploaded)

    st.success("Dataset Uploaded")

    st.write(df.head())

    pipeline = PredictionPipeline()

    prediction = pipeline.predict(df)

    st.markdown("---")

    st.subheader("Prediction Summary")

    c1, c2 = st.columns(2)

    c1.metric(
        "Records",
        len(prediction)
    )

    c2.metric(
        "Detected Anomalies",
        prediction["prediction"].sum()
    )

    st.markdown("---")

    st.dataframe(
        prediction,
        use_container_width=True
    )

    csv = prediction.to_csv(index=False)

    st.download_button(
        "Download Predictions",
        csv,
        "prediction.csv",
        "text/csv"
    )