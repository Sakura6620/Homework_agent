import json

from openai import OpenAI
from loguru import logger

from models.base_client import BaseModelClient


class DeepSeekClient(BaseModelClient):
    """DeepSeek 大模型客户端（OpenAI 兼容接口）"""

    def __init__(self):
        super().__init__("deepseek")
        self.client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )

    def chat(self, messages: list, **kwargs) -> str:
        def _call():
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                timeout=self.timeout,
                **kwargs,
            )
            return response.choices[0].message.content

        return self._retry_call(_call)

    def chat_with_tools(self, messages: list, tools: list, **kwargs) -> dict:
        """支持 Function Calling 的对话"""
        def _call():
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                tools=tools,
                timeout=self.timeout,
                **kwargs,
            )
            choice = response.choices[0]
            if choice.message.tool_calls:
                return {
                    "type": "tool_call",
                    "tool_calls": [
                        {
                            "name": tc.function.name,
                            "arguments": json.loads(tc.function.arguments),
                        }
                        for tc in choice.message.tool_calls
                    ],
                }
            return {"type": "text", "content": choice.message.content}

        return self._retry_call(_call)
