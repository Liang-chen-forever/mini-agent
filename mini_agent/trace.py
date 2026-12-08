"""工具调用 trace：每个会话一个 JSONL 文件，逐行记录每次工具执行。"""
import json
import time
from pathlib import Path


class Tracer:
    def __init__(self, data_dir: Path):
        self.dir = data_dir / "traces"
        self.dir.mkdir(parents=True, exist_ok=True)

    def log(self, session_id: str, step: int, tool: str, args: dict,
            result: str, duration_ms: float) -> None:
        record = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "session": session_id,
            "step": step,
            "tool": tool,
            "args": args,
            "ok": not result.startswith("ERROR"),
            "result": result[:500],
            "duration_ms": round(duration_ms, 1),
        }
        path = self.dir / f"{session_id}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")