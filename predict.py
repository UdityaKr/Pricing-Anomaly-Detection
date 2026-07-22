import pandas as pd

from src.prediction import PredictionPipeline

def main():

    pipeline = PredictionPipeline()

    df = pd.read_csv(
        "data/raw/retail_price.csv"
    )

    result = pipeline.predict(df)

    result.to_csv(
        "data/processed/predictions.csv",
        index=False
    )

    print(result.head())

if __name__ == "__main__":
    main()