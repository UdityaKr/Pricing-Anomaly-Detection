import pandas as pd

from src.logger import logger

from src.utils import load_config


class DataPreprocessor:

    def __init__(self):

        self.config = load_config()

    def preprocess(self, df):

        logger.info("Preprocessing Started")

        # Remove duplicate rows
        df = df.drop_duplicates()

        # Convert date column
        df["month_year"] = pd.to_datetime(df["month_year"])

        # Sort chronologically
        df = df.sort_values("month_year")

        output_path = self.config["data"]["processed_data_path"]

        df.to_csv(output_path, index=False)

        logger.info(f"Processed data saved to {output_path}")

        return df