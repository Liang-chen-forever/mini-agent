from mini_agent.memory import MemoryStore


def test_add_and_recall(tmp_path):
    m = MemoryStore(tmp_path)
    m.add("用户喜欢喝咖啡", "s1")
    assert m.recall("我喜欢喝什么咖啡来着") == ["用户喜欢喝咖啡"]


def test_recall_irrelevant_returns_empty(tmp_path):
    m = MemoryStore(tmp_path)
    m.add("用户喜欢喝咖啡", "s1")
    assert m.recall("明天股票走势如何") == []


def test_add_dedup(tmp_path):
    m = MemoryStore(tmp_path)
    m.add("用户住在广州", "s1")
    m.add("用户住在广州", "s2")
    assert len(m.recall("用户住在哪个城市", k=10)) == 1


def test_recall_top_k(tmp_path):
    m = MemoryStore(tmp_path)
    m.add("用户喜欢喝美式咖啡", "s1")
    m.add("用户喜欢喝拿铁咖啡", "s1")
    m.add("用户喜欢喝冰咖啡", "s1")
    m.add("用户的猫叫咖啡", "s1")
    assert len(m.recall("咖啡", k=2)) == 2


def test_persistence(tmp_path):
    MemoryStore(tmp_path).add("用户是后端工程师", "s1")
    assert MemoryStore(tmp_path).recall("用户的职业是工程师吗") == ["用户是后端工程师"]