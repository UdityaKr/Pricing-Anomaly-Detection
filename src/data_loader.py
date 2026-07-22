import pandas as pd

from src.utils import load_config
from src.logger import logger


class DataLoader:

    def __init__(self):
        self.config = load_config()

    def load_data(self):

        path = self.config["data"]["raw_data_path"]

        logger.info(f"Loading data from {path}")

        df = pd.read_csv(path)

        logger.info(f"Dataset Shape : {df.shape}")

        return df