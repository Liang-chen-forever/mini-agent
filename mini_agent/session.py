"""会话管理与持久化：每个会话一个 JSON 文件，多窗口互不影响，可随时续聊。

消息 role 取值：
  user      用户输入
  assistant LLM 原始输出（JSON 协议文本）
  tool      工具结果（发给 LLM 时包装成 user 角色，见 context.build_messages）
"""
import json
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

# 会话名直接拼进文件路径，必须白名单校验，防止 ../ 路径穿越
_VALID_ID = re.compile(r"[A-Za-z0-9_-]{1,64}")


def _check_id(session_id: str) -> None:
    if not _VALID_ID.fullmatch(session_id):
        raise ValueError(f"非法会话名: {session_id!r}（只允许字母/数字/下划线/连字符，最长64）")


@dataclass
class Session:
    id: str
    messages: list[dict] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)

    def append(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content, "ts": time.time()})


class SessionStore:
    def __init__(self, data_dir: Path):
        self.dir = data_dir / "sessions"
        self.dir.mkdir(parents=True, exist_ok=True)

    def _path(self, session_id: str) -> Path:
        return self.dir / f"{session_id}.json"

    def get_or_create(self, session_id: str | None = None) -> Session:
        if session_id:
            _check_id(session_id)
            if self._path(session_id).exists():
                return self.load(session_id)
        return Session(id=session_id or uuid.uuid4().hex[:8])

    def load(self, session_id: str) -> Session:
        _check_id(session_id)
        path = self._path(session_id)
        if not path.exists():
            raise KeyError(f"会话不存在: {session_id}")
        data = json.loads(path.read_text(encoding="utf-8"))
        return Session(id=data["id"], messages=data["messages"],
                       created_at=data["created_at"])

    def save(self, session: Session) -> None:
        self._path(session.id).write_text(
            json.dumps({"id": session.id, "created_at": session.created_at,
                        "messages": session.messages}, ensure_ascii=False, indent=2),
            encoding="utf-8")

    def list_ids(self) -> list[str]:
        return sorted(p.stem for p in self.dir.glob("*.json"))