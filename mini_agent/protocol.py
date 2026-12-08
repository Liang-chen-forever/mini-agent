"""LLM 输出协议与解析。

协议约定模型只输出一个 JSON 对象，二选一：
  {"thought": "...", "action": {"tool": "工具名", "args": {...}}}   继续调工具
  {"thought": "...", "final_answer": "..."}                        结束本轮

解析容错顺序：整体 JSON -> markdown 代码块 -> 首个配平的花括号片段。
解析失败抛 ProtocolError，由 Agent 把错误信息回喂给模型修正。
"""
import json
import re
from dataclasses import dataclass


class ProtocolError(Exception):
    pass


@dataclass
class ToolCall:
    tool: str
    args: dict
    thought: str


@dataclass
class FinalAnswer:
    text: str
    thought: str


Decision = ToolCall | FinalAnswer


def _extract_json(text: str) -> dict:
    text = text.strip()
    # 1) 整体就是 JSON
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # 2) ```json ... ``` 代码块
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(1))
        except json.JSONDecodeError:
            pass
    # 3) 扫描首个配平的花括号片段（忽略字符串内的花括号）
    start = text.find("{")
    if start >= 0:
        depth, in_str, escape = 0, False, False
        for i in range(start, len(text)):
            ch = text[i]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
    raise ProtocolError("输出中找不到合法 JSON 对象")


def parse_llm_output(text: str) -> Decision:
    obj = _extract_json(text)
    thought = str(obj.get("thought", ""))
    if "final_answer" in obj:
        answer = obj["final_answer"]
        if not isinstance(answer, str) or not answer.strip():
            raise ProtocolError("final_answer 必须是非空字符串")
        return FinalAnswer(text=answer, thought=thought)
    if "action" in obj:
        action = obj["action"]
        if not isinstance(action, dict):
            raise ProtocolError("action 必须是对象 {tool, args}")
        tool = action.get("tool")
        args = action.get("args", {})
        if not isinstance(tool, str) or not tool:
            raise ProtocolError("action.tool 必须是非空字符串")
        if not isinstance(args, dict):
            raise ProtocolError("action.args 必须是对象")
        return ToolCall(tool=tool, args=args, thought=thought)
    raise ProtocolError('输出必须包含 "action" 或 "final_answer" 字段')