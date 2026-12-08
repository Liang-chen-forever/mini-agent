"""真实 LLM 端到端冒烟测试：python scripts/e2e_smoke.py（需先配置 .env）。

覆盖题目核心场景：直答 / 工具链 / 带工具追问 / 双窗口隔离 / 跨会话记忆。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8")

from mini_agent.agent import Agent
from mini_agent.config import Config
from mini_agent.llm import LLMClient
from mini_agent.memory import MemoryStore
from mini_agent.session import SessionStore
from mini_agent.tools import build_default_registry
from mini_agent.trace import Tracer


def main() -> None:
    cfg = Config.from_env()
    print(f"model={cfg.model} base_url={cfg.base_url}")
    sessions = SessionStore(cfg.data_dir)
    agent = Agent(LLMClient(cfg.api_key, cfg.base_url, cfg.model),
                  build_default_registry(), sessions, MemoryStore(cfg.data_dir),
                  Tracer(cfg.data_dir), max_steps=cfg.max_steps,
                  on_event=lambda k, t: print(f"  [{k}] {t[:120]}"))

    def turn(sid: str, text: str) -> str:
        s = sessions.get_or_create(sid)
        print(f"\n=== [{sid}] 用户: {text}")
        answer = agent.run_turn(s, text)
        print(f"=== [{sid}] 回答: {answer}")
        return answer

    turn("e2e-w1", "你好，请用一句话介绍你自己")
    turn("e2e-w1", "帮我算 (128+72)*3，然后查一下广州天气，"
                   "并根据天气帮我记一条待办：提醒我是否带伞")
    turn("e2e-w1", "刚才算的结果再除以 2 是多少？")
    turn("e2e-w1", "我现在有哪些待办？")
    turn("e2e-w2", "我现在有哪些待办？")  # 应回答：没有（与 w1 隔离）
    turn("e2e-w2", "记住：我喜欢喝冰美式咖啡")
    turn("e2e-w1", "你还记得我喜欢喝什么咖啡吗？")  # 跨会话记忆召回


if __name__ == "__main__":
    main()