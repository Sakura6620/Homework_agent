import os
import time
from abc import ABC, abstractmethod
from pathlib import Path

import yaml
from loguru import logger

from utils.exceptions import ModelAPIError


def load_config():
    config_path = Path(__file__).parent.parent / "config" / "settings.yaml"
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class BaseModelClient(ABC):
    def __init__(self, config_key: str):
        config = load_config()
        model_config = config["model"][config_key]

        self.model_name = model_config["model_name"]
        self.base_url = model_config["base_url"]
        self.timeout = model_config.get("timeout", 30)
        self.max_retries = model_config.get("max_retries", 3)

        api_key_env = model_config["api_key_env"]
        self.api_key = os.getenv(api_key_env)
        if not self.api_key:
            raise ModelAPIError(f"环境变量 {api_key_env} 未设置")

    @abstractmethod
    def chat(self, messages: list, **kwargs) -> str:
        pass

    def _retry_call(self, func, *args, **kwargs):
        for attempt in range(1, self.max_retries + 1):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                logger.warning(f"API 调用失败 (第{attempt}次): {e}")
                if attempt == self.max_retries:
                    raise ModelAPIError(f"API 调用失败，已重试{self.max_retries}次: {e}")
                time.sleep(2 ** attempt)
