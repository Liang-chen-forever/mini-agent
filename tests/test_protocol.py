import pytest

from mini_agent.protocol import (FinalAnswer, ProtocolError, ToolCall,
                                 parse_llm_output)


def test_parse_action():
    d = parse_llm_output('{"thought": "要算数", "action": {"tool": "calculator", "args": {"expression": "1+1"}}}')
    assert isinstance(d, ToolCall)
    assert d.tool == "calculator"
    assert d.args == {"expression": "1+1"}
    assert d.thought == "要算数"


def test_parse_final_answer():
    d = parse_llm_output('{"thought": "可以直接答", "final_answer": "你好"}')
    assert isinstance(d, FinalAnswer)
    assert d.text == "你好"


def test_parse_markdown_fenced():
    d = parse_llm_output('```json\n{"final_answer": "好的"}\n```')
    assert isinstance(d, FinalAnswer)


def test_parse_fenced_nested_json():
    """代码块正则截到首个 } 会失败，必须由花括号扫描兜底。"""
    text = '```json\n{"action": {"tool": "todo", "args": {"action": "list"}}}\n```'
    d = parse_llm_output(text)
    assert isinstance(d, ToolCall) and d.args == {"action": "list"}


def test_parse_json_with_surrounding_text():
    d = parse_llm_output('我的决定如下：{"final_answer": "完成"} 以上。')
    assert isinstance(d, FinalAnswer)
    assert d.text == "完成"


def test_parse_braces_inside_string():
    d = parse_llm_output('{"final_answer": "包含 {花括号} 的文本"}')
    assert d.text == "包含 {花括号} 的文本"


def test_parse_args_default_empty():
    d = parse_llm_output('{"action": {"tool": "todo"}}')
    assert d.args == {}


@pytest.mark.parametrize("text", [
    "完全不是 JSON",
    '{"thought": "只有思考"}',
    '{"final_answer": ""}',
    '{"final_answer": 123}',
    '{"action": "不是对象"}',
    '{"action": {"tool": "", "args": {}}}',
    '{"action": {"tool": "todo", "args": []}}',
    '{"broken": ',
])
def test_parse_invalid(text):
    with pytest.raises(ProtocolError):
        parse_llm_output(text)