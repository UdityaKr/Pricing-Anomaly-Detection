from pathlib import Path
import yaml


class Config:
    """
    Reads project configuration from configs/config.yaml.
    """

    def __init__(self, config_path="configs/config.yaml"):
        config_path = Path(config_path)

        if not config_path.exists():
            raise FileNotFoundError(
                f"Configuration file not found: {config_path}"
            )

        with open(config_path, "r", encoding="utf-8") as file:
            self.config = yaml.safe_load(file)

    def get(self, *keys):
        value = self.config

        for key in keys:
            if key not in value:
                raise KeyError(
                    f"'{key}' not found in configuration."
                )
            value = value[key]

        return value