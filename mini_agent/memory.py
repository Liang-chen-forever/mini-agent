"""跨会话长期记忆：remember 工具写入，每轮用户输入时按相关性召回。

召回算法：字符二元组（bigram）重叠打分。选它的原因：
中文无需分词依赖、实现 20 行可讲清、对短事实句效果够用。
真实系统可替换为向量检索，接口（add/recall）不变。
"""
import json
import time
from pathlib import Path


def _bigrams(text: str) -> set[str]:
    text = "".join(text.lower().split())
    return {text[i:i + 2] for i in range(len(text) - 1)} or {text}


class MemoryStore:
    def __init__(self, data_dir: Path):
        self.path = data_dir / "memory.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _load(self) -> list[dict]:
        if self.path.exists():
            return json.loads(self.path.read_text(encoding="utf-8"))
        return []

    def add(self, content: str, source_session: str) -> None:
        items = self._load()
        if any(i["content"] == content for i in items):
            return  # 内容级去重
        items.append({"content": content, "source_session": source_session,
                      "ts": time.time()})
        self.path.write_text(json.dumps(items, ensure_ascii=False, indent=2),
                             encoding="utf-8")

    def recall(self, query: str, k: int = 3, min_score: float = 0.2) -> list[str]:
        """返回与 query 最相关的最多 k 条记忆；低于阈值视为不相关，宁缺毋滥。"""
        q = _bigrams(query)
        scored = []
        for item in self._load():
            b = _bigrams(item["content"])
            # 重叠系数：交集 / 较短一方。比 Jaccard 更适合"短查询召回长事实"
            score = len(q & b) / min(len(q), len(b))
            if score >= min_score:
                scored.append((score, item["ts"], item["content"]))
        scored.sort(reverse=True)
        return [c for _, _, c in scored[:k]]