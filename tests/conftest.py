"""共享夹具：FakeLLM 脚本化响应，全部测试离线运行，不需要真实 API Key。"""
import json

import pytest

from mini_agent.agent import Agent
from mini_agent.memory import MemoryStore
from mini_agent.session import SessionStore
from mini_agent.tools import build_default_registry
from mini_agent.trace import Tracer


class FakeLLM:
    """按顺序吐出预置输出；记录每次收到的 messages 供断言。"""

    def __init__(self, outputs: list):
        self.outputs = list(outputs)
        self.calls: list[list[dict]] = []

    def chat(self, messages: list[dict]) -> str:
        self.calls.append(messages)
        out = self.outputs.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def action(tool: str, args: dict, thought: str = "思考") -> str:
    return json.dumps({"thought": thought, "action": {"tool": tool, "args": args}},
                      ensure_ascii=False)


def final(text: str, thought: str = "思考") -> str:
    return json.dumps({"thought": thought, "final_answer": text}, ensure_ascii=False)


@pytest.fixture
def data_dir(tmp_path):
    return tmp_path


@pytest.fixture
def make_agent(data_dir):
    def _make(outputs: list, **kwargs) -> tuple[Agent, FakeLLM]:
        llm = FakeLLM(outputs)
        agent = Agent(llm, build_default_registry(), SessionStore(data_dir),
                      MemoryStore(data_dir), Tracer(data_dir), **kwargs)
        return agent, llm
    return _make