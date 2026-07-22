import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

st.set_page_config(
    page_title="PCA Visualization",
    layout="wide"
)

st.title("🎯 PCA Visualization")

@st.cache_data
def load_data():
    return pd.read_csv(
        "data/processed/final_dataset.csv"
    )

df = load_data()

features = [
    "unit_price",
    "price_change",
    "price_change_pct",
    "price_gap",
    "price_ratio",
    "freight_ratio",
    "price_volatility"
]

X = StandardScaler().fit_transform(
    df[features]
)

pca = PCA(n_components=2)

components = pca.fit_transform(X)

plot_df = pd.DataFrame()

plot_df["PC1"] = components[:, 0]
plot_df["PC2"] = components[:, 1]

plot_df["Anomaly"] = df["ml_anomaly"]

fig = px.scatter(
    plot_df,
    x="PC1",
    y="PC2",
    color="Anomaly",
    title="PCA Projection"
)

st.plotly_chart(fig, use_container_width=True)