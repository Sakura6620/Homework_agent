import sys
from loguru import logger
from pathlib import Path
import yaml


def setup_logger():
    config_path = Path(__file__).parent.parent / "config" / "settings.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    log_config = config.get("logging", {})
    log_dir = Path(__file__).parent.parent / log_config.get("dir", "logs")
    log_dir.mkdir(exist_ok=True)

    logger.remove()
    logger.add(sys.stderr, level=log_config.get("level", "INFO"))
    logger.add(
        log_dir / "app_{time}.log",
        rotation=log_config.get("rotation", "10 MB"),
        level="DEBUG",
        encoding="utf-8",
    )
    return logger
