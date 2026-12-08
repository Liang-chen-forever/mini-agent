"""工具注册机制与内置工具。

每个工具 = 名称 + 描述 + 参数 JSON Schema + 实现函数。
Schema 有两个用途：渲染进 system prompt 供 LLM 决策；执行前做参数校验。
工具异常不向上抛，统一转成 ERROR 文本回喂给模型，让模型自行纠正或放弃。
"""
import ast
import json
import operator
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass
class ToolContext:
    """工具执行所需的环境：会话隔离的 todo、跨会话的 memory。"""
    session_id: str
    data_dir: Path
    memory: "object"  # MemoryStore，避免循环导入不作强类型标注


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict  # JSON Schema（子集：type/properties/required/enum）
    func: Callable[[dict, ToolContext], str]


class ToolError(Exception):
    pass


def validate_args(schema: dict, args: dict) -> None:
    """按 Schema 子集校验参数：必填项、类型、枚举值。"""
    type_map = {"string": str, "integer": int, "number": (int, float),
                "boolean": bool, "object": dict, "array": list}
    props = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in args:
            raise ToolError(f"缺少必填参数: {key}")
    for key, value in args.items():
        if key not in props:
            raise ToolError(f"未知参数: {key}")
        spec = props[key]
        expected = type_map.get(spec.get("type"))
        if expected and not isinstance(value, expected):
            raise ToolError(f"参数 {key} 类型应为 {spec['type']}")
        if "enum" in spec and value not in spec["enum"]:
            raise ToolError(f"参数 {key} 只能是 {spec['enum']}")


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具重复注册: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def render_schemas(self) -> str:
        """渲染工具清单进 system prompt，LLM 据此自主决策。"""
        lines = []
        for t in self._tools.values():
            lines.append(f"- {t.name}: {t.description}")
            lines.append(f"  参数 Schema: {json.dumps(t.parameters, ensure_ascii=False)}")
        return "\n".join(lines)

    def execute(self, name: str, args: dict, ctx: ToolContext) -> str:
        """执行工具。任何失败都转为 'ERROR: ...' 文本，不中断 Agent 循环。"""
        tool = self._tools.get(name)
        if tool is None:
            return f"ERROR: 工具不存在: {name}，可用工具: {list(self._tools)}"
        try:
            validate_args(tool.parameters, args)
            return tool.func(args, ctx)
        except ToolError as e:
            return f"ERROR: 参数错误: {e}"
        except Exception as e:
            return f"ERROR: 工具执行失败: {type(e).__name__}: {e}"


# ---------- calculator：AST 白名单求值，杜绝 eval 注入 ----------

_ALLOWED_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        left, right = _safe_eval(node.left), _safe_eval(node.right)
        # 防止 9**9**9 这类表达式算到天荒地老
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ToolError("指数绝对值不能超过 1000")
        return _ALLOWED_OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_safe_eval(node.operand))
    raise ToolError("表达式只支持数字与 + - * / // % ** 运算")


def calculator(args: dict, ctx: ToolContext) -> str:
    try:
        tree = ast.parse(args["expression"], mode="eval")
        result = _safe_eval(tree)
    except SyntaxError as e:
        raise ToolError(f"表达式语法错误: {e.msg}") from e
    return str(result)


# ---------- todo：按会话持久化，窗口之间互不影响 ----------

def _todo_path(ctx: ToolContext) -> Path:
    d = ctx.data_dir / "todos"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{ctx.session_id}.json"


def todo(args: dict, ctx: ToolContext) -> str:
    path = _todo_path(ctx)
    items = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    action = args["action"]
    # Schema 只能表达无条件 required，条件必填在这里补：add 要 text，done/delete 要 id
    if action == "add" and not args.get("text"):
        raise ToolError("add 需要 text 参数")
    if action in ("done", "delete") and "id" not in args:
        raise ToolError(f"{action} 需要 id 参数")
    if action == "add":
        new_id = max((i["id"] for i in items), default=0) + 1
        items.append({"id": new_id, "text": args["text"], "done": False})
        msg = f"已添加待办 #{new_id}: {args['text']}"
    elif action == "list":
        if not items:
            return "当前没有待办事项"
        return "\n".join(
            f"#{i['id']} [{'x' if i['done'] else ' '}] {i['text']}" for i in items)
    elif action in ("done", "delete"):
        target = next((i for i in items if i["id"] == args["id"]), None)
        if target is None:
            raise ToolError(f"待办 #{args['id']} 不存在")
        if action == "done":
            target["done"] = True
            msg = f"待办 #{args['id']} 已完成"
        else:
            items.remove(target)
            msg = f"待办 #{args['id']} 已删除"
    else:
        raise ToolError(f"未知 action: {action}")
    path.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    return msg


# ---------- weather / search：mock 实现，确定性输出便于测试 ----------

def weather(args: dict, ctx: ToolContext) -> str:
    city = args["city"]
    # 用城市名哈希生成确定性伪数据，同一城市每次结果一致（真实项目替换为天气 API）
    seed = sum(ord(c) for c in city)
    temp = 10 + seed % 25
    conditions = ["晴", "多云", "小雨", "阴"]
    return json.dumps({"city": city, "temperature": temp,
                       "condition": conditions[seed % 4], "source": "mock"},
                      ensure_ascii=False)


_MOCK_INDEX = {
    "python": "Python 是一种解释型高级编程语言，由 Guido van Rossum 于 1991 年发布。",
    "deepseek": "DeepSeek 是中国的大模型公司，提供 deepseek-chat 等 OpenAI 兼容 API。",
    "agent": "AI Agent 指能自主感知、决策并通过工具执行任务的智能体系统。",
}


def search(args: dict, ctx: ToolContext) -> str:
    query = args["query"].lower()
    hits = [v for k, v in _MOCK_INDEX.items() if k in query]
    if not hits:
        hits = [f"（mock）关于「{args['query']}」的搜索结果：暂无收录，建议换个关键词。"]
    return "\n".join(hits)


# ---------- remember：写入跨会话长期记忆 ----------

def remember(args: dict, ctx: ToolContext) -> str:
    ctx.memory.add(args["content"], source_session=ctx.session_id)
    return f"已记住: {args['content']}"


def build_default_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(Tool(
        name="calculator",
        description="计算数学表达式，支持 + - * / // % ** 与括号",
        parameters={"type": "object", "properties": {
            "expression": {"type": "string", "description": "如 (3+5)*2"}},
            "required": ["expression"]},
        func=calculator))
    reg.register(Tool(
        name="todo",
        description="管理当前会话的待办事项：add 添加 / list 列表 / done 完成 / delete 删除",
        parameters={"type": "object", "properties": {
            "action": {"type": "string", "enum": ["add", "list", "done", "delete"]},
            "text": {"type": "string", "description": "add 时的待办内容"},
            "id": {"type": "integer", "description": "done/delete 时的待办编号"}},
            "required": ["action"]},
        func=todo))
    reg.register(Tool(
        name="weather",
        description="查询城市当前天气（mock 数据）",
        parameters={"type": "object", "properties": {
            "city": {"type": "string", "description": "城市名，如 广州"}},
            "required": ["city"]},
        func=weather))
    reg.register(Tool(
        name="search",
        description="搜索知识库获取背景信息（mock 数据）",
        parameters={"type": "object", "properties": {
            "query": {"type": "string", "description": "搜索关键词"}},
            "required": ["query"]},
        func=search))
    reg.register(Tool(
        name="remember",
        description="把用户的重要事实/偏好写入长期记忆，供以后所有会话召回",
        parameters={"type": "object", "properties": {
            "content": {"type": "string", "description": "要记住的一句话"}},
            "required": ["content"]},
        func=remember))
    return reg