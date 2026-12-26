from app import agent, llm, store


def chunk(name):
    return {"source": "p.md", "section": name, "page": None, "content": name}


def setup(monkeypatch, replies):
    monkeypatch.setattr(agent, "ask_list", lambda prompt: replies.pop(0) if replies else ["more"])
    monkeypatch.setattr(store, "search", lambda q, c, k: [chunk(q)])
    monkeypatch.setattr(llm, "answer", lambda q, chunks: "stub")


def test_searches_again_for_a_missing_rule(monkeypatch):
    setup(monkeypatch, [["urgent"], ["single supplier"]])
    result = agent.run("question", "procurement")
    assert result["searched"] == ["urgent", "single supplier"]
    assert len(result["sources"]) == 2


def test_stops_after_the_round_limit(monkeypatch):
    setup(monkeypatch, [["a"], ["b"], ["c"]])
    assert agent.run("question", "procurement")["searched"] == ["a", "b"]