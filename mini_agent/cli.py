"""命令行入口：chat 进入交互对话，sessions 列出已有会话。

多窗口用法：开两个终端，分别运行
  python -m mini_agent chat --session window1
  python -m mini_agent chat --session window2
两个会话各自持久化、互不影响，退出后随时用同名 --session 续聊。
"""
import argparse
import sys

from .agent import Agent
from .config import Config
from .llm import LLMClient, LLMError
from .memory import MemoryStore
from .session import SessionStore
from .tools import build_default_registry
from .trace import Tracer


def _print_event(kind: str, text: str) -> None:
    prefix = "  [思考]" if kind == "thought" else "  [工具]"
    print(f"{prefix} {text}")


def cmd_chat(args: argparse.Namespace) -> int:
    cfg = Config.from_env(args.data_dir)
    try:
        llm = LLMClient(cfg.api_key, cfg.base_url, cfg.model)
    except LLMError as e:
        print(f"启动失败: {e}", file=sys.stderr)
        return 1
    sessions = SessionStore(cfg.data_dir)
    try:
        session = sessions.get_or_create(args.session)
    except ValueError as e:
        print(f"启动失败: {e}", file=sys.stderr)
        return 1
    agent = Agent(llm, build_default_registry(), sessions,
                  MemoryStore(cfg.data_dir), Tracer(cfg.data_dir),
                  max_steps=cfg.max_steps, max_rounds=cfg.max_rounds,
                  char_budget=cfg.char_budget, on_event=_print_event)
    print(f"会话 [{session.id}]（输入 exit 退出，历史 {len(session.messages)} 条）")
    while True:
        try:
            user_input = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit"):
            break
        print(agent.run_turn(session, user_input))
    print(f"会话 [{session.id}] 已保存，下次用 --session {session.id} 续聊")
    return 0


def cmd_sessions(args: argparse.Namespace) -> int:
    cfg = Config.from_env(args.data_dir)
    store = SessionStore(cfg.data_dir)
    for sid in store.list_ids():
        s = store.load(sid)
        print(f"{sid}  消息数={len(s.messages)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mini-agent", description="最小可用 Agent")
    parser.add_argument("--data-dir", help="数据目录（默认 data/）")
    sub = parser.add_subparsers(dest="command", required=True)
    p_chat = sub.add_parser("chat", help="进入交互对话")
    p_chat.add_argument("--session", help="会话名；缺省则新建随机会话")
    p_chat.set_defaults(func=cmd_chat)
    p_list = sub.add_parser("sessions", help="列出已有会话")
    p_list.set_defaults(func=cmd_sessions)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())