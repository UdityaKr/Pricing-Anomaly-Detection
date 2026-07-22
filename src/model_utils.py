import os
import joblib


class ModelUtils:
    """
    Utility class for saving and loading ML models.
    """

    @staticmethod
    def save_model(model, path):
        """
        Save a model to disk.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(model, path)

    @staticmethod
    def load_model(path):
        """
        Load a saved model from disk.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model not found: {path}")

        return joblib.load(path)