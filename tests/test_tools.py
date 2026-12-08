import json

import pytest

from mini_agent.memory import MemoryStore
from mini_agent.tools import (Tool, ToolContext, ToolError, ToolRegistry,
                              build_default_registry, calculator,
                              validate_args)


@pytest.fixture
def ctx(tmp_path):
    return ToolContext(session_id="s1", data_dir=tmp_path,
                       memory=MemoryStore(tmp_path))


@pytest.fixture
def reg():
    return build_default_registry()


# ---------- calculator ----------

@pytest.mark.parametrize("expr,expected", [
    ("1+2*3", 7), ("(3+5)*2", 16), ("2**10", 1024),
    ("7/2", 3.5), ("7//2", 3), ("-5+3", -2), ("10%3", 1),
])
def test_calculator(expr, expected, ctx):
    assert float(calculator({"expression": expr}, ctx)) == expected


@pytest.mark.parametrize("expr", [
    "__import__('os').system('dir')", "open('x')", "a+1", "1;2",
])
def test_calculator_rejects_unsafe(expr, ctx):
    with pytest.raises(ToolError):
        calculator({"expression": expr}, ctx)


# ---------- 参数校验 ----------

def test_validate_missing_required():
    schema = {"properties": {"a": {"type": "string"}}, "required": ["a"]}
    with pytest.raises(ToolError, match="缺少必填"):
        validate_args(schema, {})


def test_validate_unknown_param():
    with pytest.raises(ToolError, match="未知参数"):
        validate_args({"properties": {"a": {"type": "string"}}}, {"b": 1})


def test_validate_wrong_type():
    with pytest.raises(ToolError, match="类型"):
        validate_args({"properties": {"a": {"type": "integer"}}}, {"a": "x"})


def test_validate_enum():
    with pytest.raises(ToolError, match="只能是"):
        validate_args({"properties": {"a": {"enum": ["x", "y"]}}}, {"a": "z"})


# ---------- 注册器 ----------

def test_unknown_tool_returns_error(reg, ctx):
    assert reg.execute("nope", {}, ctx).startswith("ERROR")


def test_duplicate_register(reg):
    with pytest.raises(ValueError):
        reg.register(reg.get("todo"))


def test_tool_exception_caught(ctx):
    def boom(args, ctx):
        raise RuntimeError("炸了")
    reg = ToolRegistry()
    reg.register(Tool("boom", "测试", {"type": "object", "properties": {}}, boom))
    result = reg.execute("boom", {}, ctx)
    assert result.startswith("ERROR") and "炸了" in result


def test_render_schemas_contains_all_tools(reg):
    text = reg.render_schemas()
    for name in ("calculator", "todo", "weather", "search", "remember"):
        assert name in text


# ---------- todo：持久化与会话隔离 ----------

def test_todo_lifecycle(reg, ctx):
    reg.execute("todo", {"action": "add", "text": "写周报"}, ctx)
    reg.execute("todo", {"action": "add", "text": "查天气"}, ctx)
    listing = reg.execute("todo", {"action": "list"}, ctx)
    assert "#1 [ ] 写周报" in listing and "#2 [ ] 查天气" in listing
    reg.execute("todo", {"action": "done", "id": 1}, ctx)
    assert "#1 [x] 写周报" in reg.execute("todo", {"action": "list"}, ctx)
    reg.execute("todo", {"action": "delete", "id": 2}, ctx)
    assert "查天气" not in reg.execute("todo", {"action": "list"}, ctx)


def test_todo_persisted_across_contexts(reg, tmp_path):
    ctx1 = ToolContext("s1", tmp_path, MemoryStore(tmp_path))
    reg.execute("todo", {"action": "add", "text": "买牛奶"}, ctx1)
    ctx2 = ToolContext("s1", tmp_path, MemoryStore(tmp_path))  # 模拟重启后新对象
    assert "买牛奶" in reg.execute("todo", {"action": "list"}, ctx2)


def test_todo_session_isolation(reg, tmp_path):
    a = ToolContext("window1", tmp_path, MemoryStore(tmp_path))
    b = ToolContext("window2", tmp_path, MemoryStore(tmp_path))
    reg.execute("todo", {"action": "add", "text": "窗口1的事"}, a)
    assert reg.execute("todo", {"action": "list"}, b) == "当前没有待办事项"


def test_todo_done_missing_id(reg, ctx):
    assert "ERROR" in reg.execute("todo", {"action": "done", "id": 99}, ctx)


def test_todo_conditional_required(reg, ctx):
    assert "需要 id" in reg.execute("todo", {"action": "done"}, ctx)
    assert "需要 text" in reg.execute("todo", {"action": "add"}, ctx)


def test_calculator_rejects_huge_exponent(ctx):
    with pytest.raises(ToolError, match="指数"):
        calculator({"expression": "9**9**9"}, ctx)


# ---------- weather / search / remember ----------

def test_weather_deterministic(reg, ctx):
    r1 = json.loads(reg.execute("weather", {"city": "广州"}, ctx))
    r2 = json.loads(reg.execute("weather", {"city": "广州"}, ctx))
    assert r1 == r2 and r1["city"] == "广州" and r1["source"] == "mock"


def test_search_hit_and_miss(reg, ctx):
    assert "Python" in reg.execute("search", {"query": "python 语言"}, ctx)
    assert "暂无收录" in reg.execute("search", {"query": "不存在的词"}, ctx)


def test_remember_writes_memory(reg, ctx):
    reg.execute("remember", {"content": "用户喜欢喝咖啡"}, ctx)
    assert "用户喜欢喝咖啡" in ctx.memory.recall("咖啡")