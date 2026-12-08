"""Agent 循环集成测试：全部用 FakeLLM 离线跑。"""
import json

from conftest import action, final

from mini_agent.llm import LLMError
from mini_agent.memory import MemoryStore


def test_direct_answer(make_agent):
    agent, llm = make_agent([final("你好！")])
    s = agent.sessions.get_or_create("s")
    assert agent.run_turn(s, "打个招呼") == "你好！"
    assert [m["role"] for m in s.messages] == ["user", "assistant"]
    assert agent.sessions.load("s").messages  # 已持久化


def test_tool_then_answer(make_agent, data_dir):
    agent, llm = make_agent([
        action("calculator", {"expression": "(3+5)*2"}),
        final("结果是 16"),
    ])
    s = agent.sessions.get_or_create("s")
    assert agent.run_turn(s, "算一下 (3+5)*2") == "结果是 16"
    assert any(m["role"] == "tool" and "16" in m["content"] for m in s.messages)
    trace = (data_dir / "traces" / "s.jsonl").read_text(encoding="utf-8")
    record = json.loads(trace.splitlines()[0])
    assert record["tool"] == "calculator" and record["ok"] is True
    # 第二次 LLM 调用必须能看到工具结果
    assert any("16" in m["content"] for m in llm.calls[1])


def test_multi_tool_chain(make_agent):
    agent, _ = make_agent([
        action("weather", {"city": "广州"}),
        action("todo", {"action": "add", "text": "广州今天多云，带伞"}),
        final("已查天气并记了待办"),
    ])
    s = agent.sessions.get_or_create("s")
    assert agent.run_turn(s, "查下广州天气，帮我记个待办") == "已查天气并记了待办"
    todos = json.loads((agent.sessions.dir.parent / "todos" / "s.json")
                       .read_text(encoding="utf-8"))
    assert todos[0]["text"] == "广州今天多云，带伞"


def test_pure_dialogue_followup(make_agent):
    agent, llm = make_agent([final("我叫小明"), final("你叫小明")])
    s = agent.sessions.get_or_create("s")
    agent.run_turn(s, "我叫小明")
    assert agent.run_turn(s, "我叫什么？") == "你叫小明"
    contents = " ".join(m["content"] for m in llm.calls[1])
    assert "我叫小明" in contents  # 第二轮上下文包含第一轮


def test_tool_followup_sees_previous_result(make_agent):
    agent, llm = make_agent([
        action("calculator", {"expression": "6*2"}),
        final("6*2=12"),
        final("再乘以 2 是 24"),
    ])
    s = agent.sessions.get_or_create("s")
    agent.run_turn(s, "6*2 等于几")
    assert agent.run_turn(s, "再乘以 2 呢") == "再乘以 2 是 24"
    contents = " ".join(m["content"] for m in llm.calls[2])
    assert "calculator -> 12" in contents  # 带工具的追问能看到之前的工具结果


def test_sessions_do_not_interfere(make_agent):
    agent, _ = make_agent([
        action("todo", {"action": "add", "text": "窗口1的待办"}),
        final("已记录"),
        action("todo", {"action": "list"}),
        final("窗口2没有待办"),
    ])
    s1 = agent.sessions.get_or_create("window1")
    s2 = agent.sessions.get_or_create("window2")
    agent.run_turn(s1, "记个待办：窗口1的待办")
    agent.run_turn(s2, "我有哪些待办")
    tool_msg = next(m for m in s2.messages if m["role"] == "tool")
    assert "当前没有待办事项" in tool_msg["content"]


def test_protocol_error_recovery(make_agent):
    agent, llm = make_agent(["这不是JSON", final("恢复正常")])
    s = agent.sessions.get_or_create("s")
    assert agent.run_turn(s, "你好") == "恢复正常"
    assert any("协议解析失败" in m["content"] for m in llm.calls[1])


def test_protocol_error_gives_up(make_agent):
    agent, _ = make_agent(["坏输出1", "坏输出2", "坏输出3", "坏输出4"])
    s = agent.sessions.get_or_create("s")
    assert "格式异常" in agent.run_turn(s, "你好")


def test_max_steps(make_agent):
    agent, _ = make_agent([action("calculator", {"expression": "1+1"})] * 3,
                          max_steps=3)
    s = agent.sessions.get_or_create("s")
    assert "最大步数" in agent.run_turn(s, "无限循环吧")


def test_llm_error_graceful(make_agent):
    agent, _ = make_agent([LLMError("HTTP 401: bad key")])
    s = agent.sessions.get_or_create("s")
    assert "模型调用失败" in agent.run_turn(s, "你好")


def test_tool_error_fed_back_to_model(make_agent):
    agent, llm = make_agent([
        action("calculator", {"expression": "1/0"}),
        final("除零了，无法计算"),
    ])
    s = agent.sessions.get_or_create("s")
    assert agent.run_turn(s, "算 1/0") == "除零了，无法计算"
    assert any("ERROR" in m["content"] for m in llm.calls[1])


def test_memory_recalled_into_system_prompt(make_agent, data_dir):
    MemoryStore(data_dir).add("用户喜欢喝咖啡", "old-session")
    agent, llm = make_agent([final("你喜欢喝咖啡")])
    s = agent.sessions.get_or_create("new-session")
    assert agent.run_turn(s, "还记得我喜欢喝什么咖啡吗") == "你喜欢喝咖啡"
    system = llm.calls[0][0]
    assert system["role"] == "system" and "咖啡" in system["content"]


def test_events_emitted(make_agent):
    events = []
    agent, _ = make_agent([
        action("calculator", {"expression": "1+1"}, thought="先算"),
        final("等于 2", thought="可以回答了"),
    ])
    agent.on_event = lambda kind, text: events.append((kind, text))
    agent.run_turn(agent.sessions.get_or_create("s"), "1+1")
    assert ("thought", "先算") in events
    assert any(kind == "tool" and "calculator" in text for kind, text in events)