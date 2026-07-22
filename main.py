from src.data_loader import DataLoader
from src.validation import DataValidator
from src.preprocessing import DataPreprocessor
from src.feature_engineering import FeatureEngineer
from src.anomaly_detection import StatisticalAnomalyDetector
from src.model_utils import ModelUtils
from src.evaluation import ModelEvaluator


def main():

    loader = DataLoader()
    validator = DataValidator()
    preprocessor = DataPreprocessor()
    engineer = FeatureEngineer()
    detector = StatisticalAnomalyDetector()
    evaluator = ModelEvaluator()

    # Load
    df = loader.load_data()

    validator.check_missing(df)
    validator.check_duplicates(df)

    # Preprocess
    df = preprocessor.preprocess(df)

    # Feature Engineering
    df = engineer.engineer_features(df)

    # Statistical Detection
    df = detector.detect_iqr(df)
    df = detector.detect_zscore(df)
    df = detector.detect_modified_zscore(df)
    df = detector.combine_results(df)

    # ML Models
    df, model, scaler = detector.isolation_forest(df)

    ModelUtils.save_model(
        model,
        "models/isolation_forest.pkl"
    )

    ModelUtils.save_model(
        scaler,
        "models/scaler.pkl"
    )

    df = detector.local_outlier_factor(df)
    df = detector.dbscan(df)
    df = detector.one_class_svm(df)
    df = detector.consensus_prediction(df)

    # Save Dataset
    df.to_csv(
        "data/processed/final_dataset.csv",
        index=False
    )

    # --------------------------
    # Evaluation
    # --------------------------

    summary = evaluator.generate_summary(df)

    agreement = evaluator.agreement_matrix(df)

    evaluator.pca_visualization(df)

    print("\n==============================")
    print("MODEL SUMMARY")
    print("==============================")

    print(summary)

    print("\n==============================")
    print("AGREEMENT MATRIX")
    print("==============================")

    print(agreement)

    print("\n==============================")
    print("AGREEMENT MATRIX")
    print("==============================")

    print(agreement)

    # --------------------------
    # Test Model Reload
    # --------------------------

    print("\n==============================")
    print("TESTING MODEL RELOAD")
    print("==============================")

    loaded_model = ModelUtils.load_model(
        "models/isolation_forest.pkl"
    )

    loaded_scaler = ModelUtils.load_model(
        "models/scaler.pkl"
    )

    print("✅ Isolation Forest loaded successfully.")
    print(type(loaded_model))

    print()

    print("✅ Scaler loaded successfully.")
    print(type(loaded_scaler))



    if __name__ == "__main__":
        main()
    