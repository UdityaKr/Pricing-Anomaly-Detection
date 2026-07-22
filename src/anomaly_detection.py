import numpy as np

from scipy.stats import zscore

from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.cluster import DBSCAN
from sklearn.svm import OneClassSVM

from src.logger import logger


class StatisticalAnomalyDetector:

    def __init__(self):

        self.columns = [
            "unit_price",
            "price_change",
            "price_change_pct",
            "price_gap",
            "price_ratio",
            "freight_ratio",
            "price_volatility"
        ]

    def _prepare_features(self, df):

        X = df[self.columns]

        scaler = StandardScaler()

        X_scaled = scaler.fit_transform(X)

        return X_scaled, scaler

    # ==========================================================
    # Statistical Methods
    # ==========================================================

    def detect_iqr(self, df):

        result = df.copy()
        result["iqr_anomaly"] = 0

        for col in self.columns:

            q1 = result[col].quantile(0.25)
            q3 = result[col].quantile(0.75)

            iqr = q3 - q1

            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr

            result.loc[
                (result[col] < lower) |
                (result[col] > upper),
                "iqr_anomaly"
            ] = 1

        return result

    def detect_zscore(self, df):

        result = df.copy()
        result["zscore_anomaly"] = 0

        for col in self.columns:

            scores = np.abs(zscore(result[col]))

            result.loc[scores > 3, "zscore_anomaly"] = 1

        return result

    def detect_modified_zscore(self, df):

        result = df.copy()

        result["modified_z_anomaly"] = 0

        for col in self.columns:

            median = result[col].median()

            mad = np.median(np.abs(result[col] - median))

            if mad == 0:
                continue

            modified = 0.6745 * (
                result[col] - median
            ) / mad

            result.loc[
                np.abs(modified) > 3.5,
                "modified_z_anomaly"
            ] = 1

        return result

    def combine_results(self, df):

        result = df.copy()

        result["statistical_anomaly"] = (
            (
                result["iqr_anomaly"]
                + result["zscore_anomaly"]
                + result["modified_z_anomaly"]
            ) >= 2
        ).astype(int)

        return result

    # ==========================================================
    # Isolation Forest
    # ==========================================================

    def isolation_forest(self, df):

        result = df.copy()

        X_scaled, scaler = self._prepare_features(result)

        model = IsolationForest(
            contamination=0.05,
            random_state=42,
            n_estimators=300
        )

        prediction = model.fit_predict(X_scaled)

        result["iforest_anomaly"] = np.where(
            prediction == -1,
            1,
            0
        )

        result["iforest_score"] = model.decision_function(
            X_scaled
        )

        return result, model, scaler

    # ==========================================================
    # Local Outlier Factor
    # ==========================================================

    def local_outlier_factor(self, df):

        result = df.copy()

        X_scaled, _ = self._prepare_features(result)

        model = LocalOutlierFactor(
            contamination=0.05,
            n_neighbors=20
        )

        prediction = model.fit_predict(X_scaled)

        result["lof_anomaly"] = np.where(
            prediction == -1,
            1,
            0
        )

        result["lof_score"] = model.negative_outlier_factor_

        return result

    # ==========================================================
    # DBSCAN
    # ==========================================================

    def dbscan(self, df):

        result = df.copy()

        X_scaled, _ = self._prepare_features(result)

        model = DBSCAN(
            eps=1.5,
            min_samples=8
        )

        labels = model.fit_predict(X_scaled)

        result["dbscan_anomaly"] = np.where(
            labels == -1,
            1,
            0
        )

        return result

    # ==========================================================
    # One-Class SVM
    # ==========================================================

    def one_class_svm(self, df):

        result = df.copy()

        X_scaled, _ = self._prepare_features(result)

        model = OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=0.05
        )

        prediction = model.fit_predict(X_scaled)

        result["ocsvm_anomaly"] = np.where(
            prediction == -1,
            1,
            0
        )

        result["ocsvm_score"] = model.decision_function(
            X_scaled
        )

        return result

    # ==========================================================
    # Consensus Prediction
    # ==========================================================

    def consensus_prediction(self, df):

        result = df.copy()

        model_columns = [
            "iforest_anomaly",
            "lof_anomaly",
            "dbscan_anomaly",
            "ocsvm_anomaly"
        ]

        result["ml_anomaly"] = (
            result[model_columns].sum(axis=1) >= 2
        ).astype(int)

        return result