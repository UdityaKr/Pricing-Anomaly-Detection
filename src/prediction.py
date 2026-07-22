import pandas as pd

from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.model_utils import ModelUtils


class PredictionPipeline:

    def __init__(self):

        self.preprocessor = DataPreprocessor()

        self.engineer = FeatureEngineer()

        self.model = ModelUtils.load_model(
            "models/isolation_forest.pkl"
        )

        self.scaler = ModelUtils.load_model(
            "models/scaler.pkl"
        )

        self.features = [
            "unit_price",
            "price_change",
            "price_change_pct",
            "price_gap",
            "price_ratio",
            "freight_ratio",
            "price_volatility"
        ]

    def predict(self, df):

        df = self.preprocessor.preprocess(df)

        df = self.engineer.engineer_features(df)

        X = self.scaler.transform(
            df[self.features]
        )

        prediction = self.model.predict(X)

        df["prediction"] = (
            prediction == -1
        ).astype(int)

        df["anomaly_score"] = (
            self.model.decision_function(X)
        )

        return df