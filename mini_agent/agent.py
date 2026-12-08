"""Agent 核心循环（Runtime）。

一轮对话 run_turn 的流程：
  用户输入 -> 召回记忆 -> [LLM -> 解析 -> 工具执行 -> 结果回填] 循环 -> 最终回答
退出条件：模型给出 final_answer / 达到最大步数 / 连续解析失败 / LLM 调用失败。
所有中间消息（含思考与工具结果）都写入 session，追问时模型能看到完整过程。
"""
import time
from typing import Callable

from .context import build_messages, build_system_prompt
from .llm import LLMClient, LLMError
from .memory import MemoryStore
from .protocol import FinalAnswer, ProtocolError, ToolCall, parse_llm_output
from .session import Session, SessionStore
from .tools import ToolContext, ToolRegistry
from .trace import Tracer

MAX_PROTOCOL_RETRIES = 2  # 连续解析失败上限，超过则终止本轮


class Agent:
    def __init__(self, llm: LLMClient, registry: ToolRegistry,
                 sessions: SessionStore, memory: MemoryStore, tracer: Tracer,
                 max_steps: int = 8, max_rounds: int = 20,
                 char_budget: int = 12000,
                 on_event: Callable[[str, str], None] | None = None):
        self.llm = llm
        self.registry = registry
        self.sessions = sessions
        self.memory = memory
        self.tracer = tracer
        self.max_steps = max_steps
        self.max_rounds = max_rounds
        self.char_budget = char_budget
        self.on_event = on_event or (lambda kind, text: None)

    def run_turn(self, session: Session, user_input: str) -> str:
        session.append("user", user_input)
        # 召回时机：每轮用户输入后、组装上下文前；放置方式：注入 system prompt
        memories = self.memory.recall(user_input)
        system_prompt = build_system_prompt(self.registry.render_schemas(), memories)
        ctx = ToolContext(session_id=session.id,
                          data_dir=self.sessions.dir.parent, memory=self.memory)

        protocol_failures = 0
        answer = ""
        for step in range(1, self.max_steps + 1):
            messages = build_messages(session.messages, system_prompt,
                                      self.max_rounds, self.char_budget)
            try:
                output = self.llm.chat(messages)
            except LLMError as e:
                answer = f"抱歉，模型调用失败：{e}"
                session.append("assistant", answer)
                break
            session.append("assistant", output)

            try:
                decision = parse_llm_output(output)
            except ProtocolError as e:
                protocol_failures += 1
                if protocol_failures > MAX_PROTOCOL_RETRIES:
                    answer = "抱歉，模型输出格式异常，本轮终止。"
                    session.append("assistant", answer)
                    break
                # 把解析错误回喂给模型，让它按协议重新输出
                session.append("tool", f"协议解析失败: {e}。请只输出符合协议的单个 JSON 对象。")
                continue
            protocol_failures = 0

            if isinstance(decision, FinalAnswer):
                if decision.thought:
                    self.on_event("thought", decision.thought)
                answer = decision.text
                break

            assert isinstance(decision, ToolCall)
            if decision.thought:
                self.on_event("thought", decision.thought)
            self.on_event("tool", f"{decision.tool}({decision.args})")
            start = time.perf_counter()
            result = self.registry.execute(decision.tool, decision.args, ctx)
            self.tracer.log(session.id, step, decision.tool, decision.args,
                            result, (time.perf_counter() - start) * 1000)
            session.append("tool", f"{decision.tool} -> {result}")
        else:
            answer = f"已达到单轮最大步数（{self.max_steps}），任务可能未完成，请拆分后重试。"
            session.append("assistant", answer)

        self.sessions.save(session)
        return answer