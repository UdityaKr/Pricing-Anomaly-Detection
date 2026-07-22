import os
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.logger import logger


class ModelEvaluator:

    def __init__(self):

        self.feature_columns = [
            "unit_price",
            "price_change",
            "price_change_pct",
            "price_gap",
            "price_ratio",
            "freight_ratio",
            "price_volatility"
        ]

        os.makedirs("reports", exist_ok=True)

    # --------------------------------------------------
    # Summary
    # --------------------------------------------------

    def generate_summary(self, df):

        summary = {
            "IQR": int(df["iqr_anomaly"].sum()),
            "ZScore": int(df["zscore_anomaly"].sum()),
            "Modified Z": int(df["modified_z_anomaly"].sum()),
            "Statistical": int(df["statistical_anomaly"].sum()),
            "Isolation Forest": int(df["iforest_anomaly"].sum()),
            "LOF": int(df["lof_anomaly"].sum()),
            "DBSCAN": int(df["dbscan_anomaly"].sum()),
            "One-Class SVM": int(df["ocsvm_anomaly"].sum()),
            "Consensus ML": int(df["ml_anomaly"].sum())
        }

        summary_df = pd.DataFrame(
            summary.items(),
            columns=["Method", "Anomalies"]
        )

        summary_df.to_csv(
            "reports/model_summary.csv",
            index=False
        )

        logger.info("Model summary generated")

        return summary_df

    # --------------------------------------------------
    # Agreement Matrix
    # --------------------------------------------------

    def agreement_matrix(self, df):

        cols = [
            "statistical_anomaly",
            "iforest_anomaly",
            "lof_anomaly",
            "dbscan_anomaly",
            "ocsvm_anomaly",
            "ml_anomaly"
        ]

        agreement = df[cols].corr()

        agreement.to_csv(
            "reports/agreement_matrix.csv"
        )

        logger.info("Agreement matrix saved")

        return agreement

    # --------------------------------------------------
    # PCA Visualization
    # --------------------------------------------------

    def pca_visualization(self, df):

        scaler = StandardScaler()

        X = scaler.fit_transform(
            df[self.feature_columns]
        )

        pca = PCA(n_components=2)

        components = pca.fit_transform(X)

        plot_df = pd.DataFrame(
            components,
            columns=["PC1", "PC2"]
        )

        plot_df["Anomaly"] = df["ml_anomaly"]

        plt.figure(figsize=(10, 6))

        normal = plot_df[
            plot_df["Anomaly"] == 0
        ]

        anomaly = plot_df[
            plot_df["Anomaly"] == 1
        ]

        plt.scatter(
            normal["PC1"],
            normal["PC2"],
            alpha=0.6,
            label="Normal"
        )

        plt.scatter(
            anomaly["PC1"],
            anomaly["PC2"],
            alpha=0.9,
            label="Anomaly"
        )

        plt.title("PCA Projection of Detected Anomalies")
        plt.xlabel("Principal Component 1")
        plt.ylabel("Principal Component 2")
        plt.legend()

        plt.tight_layout()

        plt.savefig(
            "reports/pca_anomalies.png"
        )

        plt.close()

        logger.info("PCA visualization saved")