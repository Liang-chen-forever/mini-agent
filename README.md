# mini-agent：从零实现的最小可用 Agent

不依赖任何 Agent 框架（langgraph / openhands 等），核心 Runtime 全部手写。
唯一第三方运行依赖是 `requests`（HTTP 客户端），LLM 走 DeepSeek 的 OpenAI 兼容接口。

## 运行方式

```bash
pip install -r requirements.txt

# 配置 key（.env 已被 .gitignore 排除，代码与仓库中不含任何真实 key）
cp .env.example .env   # 然后填入 DEEPSEEK_API_KEY

# 窗口 1：查天气、记待办
python -m mini_agent chat --session window1

# 窗口 2（另开一个终端）：写周报、记待办 —— 与窗口 1 完全隔离
python -m mini_agent chat --session window2

# 退出后随时续聊：同名 --session 即恢复完整历史
python -m mini_agent chat --session window1

# 查看已有会话
python -m mini_agent sessions
```

运行测试（全部离线，用 FakeLLM，不需要 key）：

```bash
python -m pytest tests -q     # 82 个用例
```

## 系统设计

### 模块划分（每个文件一个职责）

```
用户输入
   │
   ▼
cli.py ──── 交互入口，多会话命令行
   │
   ▼
agent.py ── 核心循环 Runtime
   │  ├─ memory.py    跨会话长期记忆（召回）
   │  ├─ context.py   上下文组装 + 轮次限制 + 压缩
   │  ├─ llm.py       DeepSeek HTTP 客户端（超时/重试）
   │  ├─ protocol.py  LLM 输出解析（思考/工具调用/最终答案）
   │  ├─ tools.py     工具注册器 + calculator/todo/weather/search/remember
   │  ├─ trace.py     工具调用 JSONL 日志
   │  └─ session.py   会话持久化（每会话一个 JSON 文件）
   ▼
最终回答
```

### 核心循环（agent.py `run_turn`）

```
用户输入 → 召回记忆 → ┌─ LLM → 解析 ─┬─ final_answer → 返回用户
                      │              └─ action → 执行工具 → 结果回填 ─┐
                      └──────────────────────────────────────────────┘
退出条件：final_answer / 最大步数(默认8) / 连续解析失败(>2) / LLM 调用失败
```

所有中间消息（用户输入、模型原始输出、工具结果）都写入 session 并持久化，
因此**纯对话追问**和**带工具的追问**天然支持：下一轮组装上下文时模型能看到
之前说了什么、调了什么工具、拿到了什么结果。

### LLM 决策协议（protocol.py）

system prompt 注入工具清单（名称/描述/参数 JSON Schema），模型每次只输出一个 JSON：

```json
{"thought": "思考过程", "action": {"tool": "calculator", "args": {"expression": "1+1"}}}
{"thought": "思考过程", "final_answer": "给用户的回答"}
```

解析容错三级：整体 JSON → markdown 代码块 → 扫描首个配平花括号（忽略字符串内花括号）。
解析失败不崩溃：把错误信息作为反馈回喂给模型让它重新输出，连续失败超过 2 次才终止。

**为什么不用原生 function calling？** 题目要求自行实现输出解析逻辑；文本协议把
"思考→决策→行动"全过程显式化，且换任何模型都能跑。代价是可靠性依赖模型遵循协议
（生产环境原生 function calling 由服务端保证格式，更稳）。解析容错 + 错误回喂
就是对这一代价的工程补偿。

### 工具（tools.py）

| 工具 | 说明 |
|---|---|
| todo | add/list/done/delete，按会话持久化到 `data/todos/<session>.json`，窗口间隔离 |
| calculator | AST 白名单求值（只允许数字与四则/幂/取模），杜绝 `eval` 注入 |
| weather | mock，城市名哈希生成确定性数据，便于测试 |
| search | mock，内置小知识库 |
| remember | 把用户事实写入跨会话长期记忆 |

注册机制：`Tool(name, description, parameters_schema, func)`。Schema 两用——
渲染进 system prompt 供 LLM 决策；执行前校验必填/类型/枚举。
工具任何异常统一转成 `ERROR: ...` 文本回喂模型，让模型自行修正参数或如实告知用户，
不中断循环。

### Session 管理（session.py）

每个会话一个 `data/sessions/<id>.json`，含完整消息历史。
会话名白名单校验（字母/数字/下划线/连字符），因为它直接拼进文件路径，防 `../` 穿越。
`--session window1` / `--session window2` 即题目中的两个独立窗口：
各自读写各自的文件，互不影响；进程退出后同名恢复即续聊。
已知局限：同一会话名被两个进程同时打开时是"后写覆盖"，题目场景（各窗口独立会话）不涉及。

### Context 管理（context.py）

- **轮次限制**：只取最近 `max_rounds`（默认 20）轮进入上下文，一轮 = 一条用户消息 + 其后的模型输出与工具结果。
- **基础压缩**（确定性、零额外 LLM 调用，三步递进）：
  1. 超字符预算（默认 12000）时，旧轮次的工具结果截断到 200 字符——工具原始输出最占空间、且旧结果通常已被消化进后续回答；
  2. 仍超预算则从最旧轮次开始丢弃，生成一行话题摘要占位；最近一轮永不丢弃；
  3. 兜底：只剩最近一轮仍超预算时，连它的工具结果也截断（保预算，不丢轮）。
- 压缩只影响"发给 LLM 的视图"，session 文件里的完整历史永远保留。

### Memory：召回时机与放置方式（memory.py）

- **写入时机**：模型判断用户陈述了重要事实/偏好时，自主调用 `remember` 工具写入 `data/memory.json`（内容级去重，记录来源会话）。
- **召回时机**：每轮用户输入之后、组装上下文之前，用本轮输入对全部记忆打分，取 top-3、低于相关性阈值的宁缺毋滥（避免无关记忆污染上下文）。
- **放置方式**：召回结果注入 **system prompt** 的"相关长期记忆"区——与会话历史分离，模型知道这是背景参考而非本轮对话内容。
- **打分算法**：字符 bigram 重叠系数（交集 / 较短一方）。中文免分词依赖、20 行可讲清、对"短查询召回长事实"友好。真实系统可换向量检索，`add/recall` 接口不变。
- 记忆是**跨会话**的：窗口 1 里记住的偏好，窗口 2 提问时也能召回（todo 则按会话隔离——这是两类信息不同的生命周期）。

### 异常处理与可观测性

- LLM：网络错误/429/5xx 指数退避重试（默认 2 次）；4xx 直接失败；最终失败给用户明确提示而非崩溃。
- 协议：解析失败回喂重试，连续失败超限终止。
- 工具：参数校验失败/执行异常 → ERROR 文本回喂。
- trace：每次工具调用写一行 JSONL 到 `data/traces/<session>.jsonl`（时间、步数、工具、参数、成败、结果摘要、耗时 ms）。

### 测试（tests/，82 个用例）

FakeLLM 按脚本吐输出并记录收到的 messages，全部离线可复现：
- 协议解析：合法/代码块（含嵌套 JSON）/夹杂文本/字符串内花括号/8 种非法输入
- LLM 客户端：缺 key、null content、401 不重试、5xx 退避重试后成功
- 工具：计算正确性/注入拒绝/超大指数拒绝、参数校验与条件必填、todo 生命周期/持久化/会话隔离、异常捕获
- 会话：存取往返、同名恢复、隔离、非法会话名/路径穿越拒绝
- 上下文：轮次截断、tool→user 映射、压缩三步递进正确叠加、最近一轮保护
- 记忆：召回相关性、去重、top-k、持久化
- Agent 集成：直答、单工具、多工具链、两类追问、双窗口隔离、协议恢复/放弃、最大步数、LLM 失败、工具错误回喂、记忆注入、事件回调

## 安全

API Key 只从环境变量 / `.env` 读取；`.env`、`data/` 均在 `.gitignore` 中；
代码、测试、文档里没有任何真实 key（测试全部离线）。

## AI 辅助开发记录

见 [docs/ai-prompts.md](docs/ai-prompts.md)。