from src.logger import logger


class DataValidator:

    @staticmethod
    def check_missing(df):

        missing = df.isnull().sum()

        logger.info("Missing Values Checked")

        return missing

    @staticmethod
    def check_duplicates(df):

        duplicates = df.duplicated().sum()

        logger.info(f"Duplicate Rows : {duplicates}")

        return duplicates