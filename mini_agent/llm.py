"""DeepSeek Chat 客户端：只做 HTTP 调用与重试，不关心 Agent 逻辑。"""
import time

import requests


class LLMError(Exception):
    """LLM 调用失败（网络错误、非 2xx、响应格式异常）。"""


class LLMClient:
    def __init__(self, api_key: str, base_url: str, model: str,
                 timeout: float = 60, max_retries: int = 2):
        if not api_key:
            raise LLMError("缺少 DEEPSEEK_API_KEY，请在环境变量或 .env 中配置")
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def chat(self, messages: list[dict]) -> str:
        """发送 messages，返回模型输出文本。429/5xx/网络错误做有限次指数退避重试。"""
        url = f"{self.base_url}/chat/completions"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        payload = {"model": self.model, "messages": messages, "temperature": 0}
        last_err = ""
        for attempt in range(self.max_retries + 1):
            try:
                resp = requests.post(url, json=payload, headers=headers,
                                     timeout=self.timeout)
                if resp.status_code == 200:
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    if not isinstance(content, str):
                        raise LLMError(f"响应 content 不是字符串: {content!r}")
                    return content
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code not in (429, 500, 502, 503, 504):
                    break  # 4xx（如 401/400）重试无意义，直接失败
            except requests.RequestException as e:
                last_err = f"网络错误: {e}"
            except (ValueError, KeyError, IndexError) as e:
                raise LLMError(f"响应格式异常: {e}") from e
            if attempt < self.max_retries:
                time.sleep(2 ** attempt)
        raise LLMError(last_err)