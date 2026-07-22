import numpy as np
from src.logger import logger


class FeatureEngineer:

    def engineer_features(self, df):

        logger.info("Feature Engineering Started")

        df = df.copy()

        # -----------------------------
        # Price Change
        # -----------------------------
        df["price_change"] = df["unit_price"] - df["lag_price"]

        # -----------------------------
        # Price Change Percentage
        # -----------------------------
        df["price_change_pct"] = np.where(
            df["lag_price"] != 0,
            ((df["unit_price"] - df["lag_price"]) / df["lag_price"]) * 100,
            0
        )

        # -----------------------------
        # Average Competitor Price
        # -----------------------------
        df["avg_comp_price"] = (
            df["comp_1"] +
            df["comp_2"] +
            df["comp_3"]
        ) / 3

        # -----------------------------
        # Price Gap
        # -----------------------------
        df["price_gap"] = (
            df["unit_price"] -
            df["avg_comp_price"]
        )

        # -----------------------------
        # Price Ratio
        # -----------------------------
        df["price_ratio"] = np.where(
            df["avg_comp_price"] != 0,
            df["unit_price"] / df["avg_comp_price"],
            0
        )

        # -----------------------------
        # Freight Ratio
        # -----------------------------
        df["freight_ratio"] = np.where(
            df["unit_price"] != 0,
            df["freight_price"] / df["unit_price"],
            0
        )

        # -----------------------------
        # Revenue Per Customer
        # -----------------------------
        df["revenue_per_customer"] = np.where(
            df["customers"] != 0,
            df["total_price"] / df["customers"],
            0
        )

        # -----------------------------
        # Quantity Per Customer
        # -----------------------------
        df["qty_per_customer"] = np.where(
            df["customers"] != 0,
            df["qty"] / df["customers"],
            0
        )

        # -----------------------------
        # Competitor Price Standard Deviation
        # -----------------------------
        df["comp_price_std"] = df[
            ["comp_1", "comp_2", "comp_3"]
        ].std(axis=1)

        # -----------------------------
        # Competitor Price Range
        # -----------------------------
        df["comp_price_range"] = (
            df[
                ["comp_1", "comp_2", "comp_3"]
            ].max(axis=1)
            -
            df[
                ["comp_1", "comp_2", "comp_3"]
            ].min(axis=1)
        )

        # -----------------------------
        # Price Volatility
        # -----------------------------
        df["price_volatility"] = df["price_change_pct"].abs()

        # -----------------------------
        # Premium Product Flag
        # -----------------------------
        median_price = df["unit_price"].median()

        df["is_premium"] = (
            df["unit_price"] > median_price
        ).astype(int)

        # -----------------------------
        # Save Engineered Dataset
        # -----------------------------
        output_path = "data/processed/retail_price_engineered.csv"

        df.to_csv(output_path, index=False)

        logger.info(f"Engineered dataset saved to {output_path}")

        logger.info("Feature Engineering Completed")

        return df