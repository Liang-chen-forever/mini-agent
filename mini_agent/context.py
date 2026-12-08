"""上下文组装：system prompt + 历史消息，含最大轮次限制与基础压缩。

压缩策略（确定性、零额外 LLM 调用，三步递进）：
  一级：超字符预算时，把旧轮次的工具结果截断到 200 字符（工具原始输出最占空间）
  二级：仍超预算时，从最旧轮次开始丢弃，并生成一行话题摘要占位，保留最近轮次
  兜底：只剩最近一轮仍超预算时，连它的工具结果也截断（保预算，不丢轮）
被压缩的只是"发给 LLM 的视图"，session 文件里的完整历史永远保留。
"""

SYSTEM_TEMPLATE = """你是一个能通过工具完成任务的助手。

可用工具：
{tools}

输出协议：每次只输出一个 JSON 对象（不要输出其他文字），二选一：
1. 需要调用工具：{{"thought": "你的思考", "action": {{"tool": "工具名", "args": {{参数}}}}}}
2. 可以直接回答：{{"thought": "你的思考", "final_answer": "给用户的最终回答"}}

规则：
- 严格依据工具返回结果回答，不要编造工具结果。
- 工具返回 ERROR 时，修正参数重试或换工具，无法完成就如实告知用户。
- 用户的重要事实/偏好可用 remember 工具记录。
- final_answer 用中文，简洁自然。
{memory}"""

TOOL_RESULT_PREFIX = "[工具执行结果] "
TOOL_RESULT_KEEP = 200  # 一级压缩时旧工具结果保留的字符数


def build_system_prompt(tools_prompt: str, memories: list[str]) -> str:
    memory = ""
    if memories:
        memory = "\n与本次提问相关的长期记忆（供参考）：\n" + "\n".join(
            f"- {m}" for m in memories)
    return SYSTEM_TEMPLATE.format(tools=tools_prompt, memory=memory)


def _split_rounds(messages: list[dict]) -> list[list[dict]]:
    """按用户消息切分轮次：一轮 = 一条 user + 其后的 assistant/tool 消息。"""
    rounds: list[list[dict]] = []
    for msg in messages:
        if msg["role"] == "user" or not rounds:
            rounds.append([])
        rounds[-1].append(msg)
    return rounds


def _to_llm_message(msg: dict) -> dict:
    if msg["role"] == "tool":
        return {"role": "user", "content": TOOL_RESULT_PREFIX + msg["content"]}
    return {"role": msg["role"], "content": msg["content"]}


def _truncate_tool(msg: dict) -> dict:
    if len(msg["content"]) > TOOL_RESULT_KEEP:
        return {**msg, "content": msg["content"][:TOOL_RESULT_KEEP] + "...[已截断]"}
    return msg


def build_messages(session_messages: list[dict], system_prompt: str,
                   max_rounds: int = 20, char_budget: int = 12000) -> list[dict]:
    rounds = _split_rounds(session_messages)[-max_rounds:]

    def size() -> int:
        return sum(len(m["content"]) for r in rounds for m in r)

    # 一级压缩：截断旧轮次（除最后一轮外）的工具结果。
    # 注意直接改写 rounds 的副本，而不是只改展开后的 history——
    # 否则二级压缩重建历史时会把截断还原（两级必须叠加）。
    if size() > char_budget:
        rounds = [[_truncate_tool(m) if m["role"] == "tool" else m for m in r]
                  for r in rounds[:-1]] + rounds[-1:]

    # 二级压缩：丢弃最旧轮次，留一行话题摘要；最近一轮永不丢弃
    dropped_topics = []
    while len(rounds) > 1 and size() > char_budget:
        oldest = rounds.pop(0)
        first_user = next(m for m in oldest if m["role"] == "user")
        dropped_topics.append(first_user["content"][:30])

    # 兜底：只剩最后一轮仍超预算时，连它的工具结果也截断（保预算，不丢轮）
    if size() > char_budget:
        rounds[-1] = [_truncate_tool(m) if m["role"] == "tool" else m
                      for m in rounds[-1]]

    history = [m for r in rounds for m in r]
    if dropped_topics:
        summary = {"role": "user",
                   "content": "[历史摘要] 更早的对话已压缩，涉及话题：" + "；".join(dropped_topics)}
        history.insert(0, summary)

    return [{"role": "system", "content": system_prompt}] + [
        _to_llm_message(m) for m in history]