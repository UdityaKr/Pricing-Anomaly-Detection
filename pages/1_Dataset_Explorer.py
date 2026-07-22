import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Dataset Explorer",
    layout="wide"
)

st.title("Dataset Explorer")

@st.cache_data
def load_data():

    return pd.read_csv(
        "data/processed/final_dataset.csv"
    )

df = load_data()

st.sidebar.header("Filters")

category = st.sidebar.multiselect(
    "Category",
    sorted(df["product_category_name"].unique())
)

year = st.sidebar.multiselect(
    "Year",
    sorted(df["year"].unique())
)

month = st.sidebar.multiselect(
    "Month",
    sorted(df["month"].unique())
)

only_anomaly = st.sidebar.checkbox(
    "Show ML Anomalies Only"
)

filtered = df.copy()

if category:
    filtered = filtered[
        filtered["product_category_name"].isin(category)
    ]

if year:
    filtered = filtered[
        filtered["year"].isin(year)
    ]

if month:
    filtered = filtered[
        filtered["month"].isin(month)
    ]

if only_anomaly:
    filtered = filtered[
        filtered["ml_anomaly"] == 1
    ]

st.header("Dataset Summary")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "Rows",
    len(filtered)
)

c2.metric(
    "Products",
    filtered["product_id"].nunique()
)

c3.metric(
    "Categories",
    filtered["product_category_name"].nunique()
)

c4.metric(
    "ML Anomalies",
    filtered["ml_anomaly"].sum()
)

st.markdown("---")

st.dataframe(
    filtered,
    use_container_width=True,
    height=600
)

csv = filtered.to_csv(index=False)

st.download_button(
    label="Download Filtered Dataset",
    data=csv,
    file_name="filtered_dataset.csv",
    mime="text/csv"
)