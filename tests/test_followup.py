from app import followup, llm, main, store


def test_no_history_leaves_question_alone():
    assert followup.standalone("Who approves it?", []) == "Who approves it?"


def test_ask_searches_with_the_rewritten_question(monkeypatch):
    seen = {}
    full = "How many quotations for a NPR 40,000 purchase?"
    monkeypatch.setattr(followup, "standalone", lambda q, h: full)
    monkeypatch.setattr(store, "search", lambda q, c, k: seen.update(q=q) or [
        {"source": "policy.md", "section": "Quotations", "page": None, "content": "x"}])
    monkeypatch.setattr(llm, "answer", lambda q, c: "stub")

    query = main.Ask(question="And quotations?", collection="procurement",
                     history=[{"role": "user", "content": "A NPR 40,000 purchase"}])
    result = main.ask(query)

    assert seen["q"] == full
    assert result["searched_for"] == full