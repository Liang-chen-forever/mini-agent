import pytest

from mini_agent.session import SessionStore


def test_create_random_id(tmp_path):
    s = SessionStore(tmp_path).get_or_create()
    assert len(s.id) == 8 and s.messages == []


def test_save_load_roundtrip(tmp_path):
    store = SessionStore(tmp_path)
    s = store.get_or_create("window1")
    s.append("user", "你好")
    s.append("assistant", '{"final_answer": "你好呀"}')
    store.save(s)
    loaded = store.load("window1")
    assert loaded.id == "window1"
    assert [m["content"] for m in loaded.messages] == ["你好", '{"final_answer": "你好呀"}']


def test_get_or_create_resumes_existing(tmp_path):
    store = SessionStore(tmp_path)
    s = store.get_or_create("w")
    s.append("user", "第一轮")
    store.save(s)
    resumed = store.get_or_create("w")
    assert len(resumed.messages) == 1


def test_sessions_isolated(tmp_path):
    store = SessionStore(tmp_path)
    a, b = store.get_or_create("a"), store.get_or_create("b")
    a.append("user", "A 的消息")
    store.save(a)
    store.save(b)
    assert store.load("b").messages == []
    assert store.list_ids() == ["a", "b"]


def test_load_missing_raises(tmp_path):
    with pytest.raises(KeyError):
        SessionStore(tmp_path).load("missing")


@pytest.mark.parametrize("bad_id", ["../evil", "a/b", "..", "x" * 65, "中文名"])
def test_invalid_session_id_rejected(tmp_path, bad_id):
    store = SessionStore(tmp_path)
    with pytest.raises(ValueError):
        store.get_or_create(bad_id)
    with pytest.raises(ValueError):
        store.load(bad_id)