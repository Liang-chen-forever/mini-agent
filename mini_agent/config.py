# 运行配置全部来自环境变量（或项目根目录 .env 文件），代码与仓库中绝不出现真实 API Key。
import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(path: Path) -> None:
    """极简 .env 解析：KEY=VALUE 行写入环境变量，已存在的环境变量优先。"""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class Config:
    api_key: str
    base_url: str
    model: str
    data_dir: Path
    max_steps: int          # 单轮对话内工具循环的最大步数
    max_rounds: int         # 塞入上下文的最大历史轮数
    char_budget: int        # 上下文字符预算，超出触发压缩

    @classmethod
    def from_env(cls, data_dir: str | None = None) -> "Config":
        load_dotenv(Path.cwd() / ".env")
        return cls(
            api_key=os.environ.get("DEEPSEEK_API_KEY", ""),
            base_url=os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
            model=os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"),
            data_dir=Path(data_dir or os.environ.get("MINI_AGENT_DATA_DIR", "data")),
            max_steps=int(os.environ.get("MINI_AGENT_MAX_STEPS", "8")),
            max_rounds=int(os.environ.get("MINI_AGENT_MAX_ROUNDS", "20")),
            char_budget=int(os.environ.get("MINI_AGENT_CHAR_BUDGET", "12000")),
        )