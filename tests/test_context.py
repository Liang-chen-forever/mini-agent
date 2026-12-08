from mini_agent.context import (TOOL_RESULT_PREFIX, build_messages,
                                build_system_prompt)


def _round(topic: str, tool_result: str | None = None):
    msgs = [{"role": "user", "content": topic}]
    if tool_result is not None:
        msgs += [{"role": "assistant", "content": '{"action": ...}'},
                 {"role": "tool", "content": tool_result}]
    msgs.append({"role": "assistant", "content": '{"final_answer": "好的"}'})
    return msgs


def test_system_prompt_contains_tools_and_memory():
    prompt = build_system_prompt("- calculator: 计算", ["用户喜欢喝咖啡"])
    assert "calculator" in prompt and "咖啡" in prompt and "final_answer" in prompt


def test_tool_role_mapped_to_user():
    msgs = build_messages(_round("查天气", "weather -> 晴"), "sys")
    tool_msgs = [m for m in msgs if m["content"].startswith(TOOL_RESULT_PREFIX)]
    assert len(tool_msgs) == 1 and tool_msgs[0]["role"] == "user"


def test_max_rounds_keeps_recent():
    history = [m for i in range(10) for m in _round(f"话题{i}")]
    msgs = build_messages(history, "sys", max_rounds=3)
    contents = " ".join(m["content"] for m in msgs)
    assert "话题9" in contents and "话题7" in contents
    assert "话题6" not in contents and "话题0" not in contents


def test_compression_truncates_old_tool_results():
    big = "x" * 5000
    history = _round("旧话题", big) + _round("新话题", "最新结果")
    msgs = build_messages(history, "sys", char_budget=1000)
    old_tool = next(m for m in msgs if m["content"].startswith(TOOL_RESULT_PREFIX))
    assert "[已截断]" in old_tool["content"]
    assert len(old_tool["content"]) < 300
    assert any("最新结果" in m["content"] for m in msgs)  # 最近一轮不截断


def test_compression_drops_oldest_rounds_with_summary():
    history = [m for i in range(6) for m in _round(f"话题{i}", "y" * 500)]
    msgs = build_messages(history, "sys", char_budget=800)
    contents = " ".join(m["content"] for m in msgs)
    assert "[历史摘要]" in contents
    assert "话题5" in contents          # 最近一轮必须保留
    assert "话题0" in contents          # 被丢弃轮次的话题出现在摘要里
    assert not any(m["content"] == "话题0" for m in msgs)  # 原始消息已丢弃


def test_last_round_never_dropped():
    history = _round("唯一话题", "z" * 99999)
    msgs = build_messages(history, "sys", char_budget=100)
    assert any("唯一话题" in m["content"] for m in msgs)


def test_compression_stages_compose():
    """回归：二级压缩不得把一级截断还原；兜底截断保证最终不超预算太多。"""
    history = [m for i in range(4) for m in _round(f"话题{i}", "x" * 5000)]
    msgs = build_messages(history, "sys", char_budget=700)
    tool_msgs = [m for m in msgs if m["content"].startswith(TOOL_RESULT_PREFIX)]
    assert all(len(m["content"]) < 300 for m in tool_msgs)  # 全部被截断
    assert any("话题3" in m["content"] for m in msgs)       # 最近一轮保留
    assert any("[历史摘要]" in m["content"] for m in msgs)