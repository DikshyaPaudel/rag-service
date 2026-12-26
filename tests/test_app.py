"""Run with: python -m pytest -q   (needs the database; makes no Gemini calls)"""
import pytest
from fastapi.testclient import TestClient

from app import llm, loaders, main

HEADERS = {"x-api-key": "test-key"}
COLLECTION = "pytest"


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("RAG_API_KEY", "test-key")
    monkeypatch.setattr(llm, "embed", lambda texts, task: [str([0.1] * 768) for _ in texts])
    with TestClient(main.app) as c:
        yield c
        c.delete("/documents", headers=HEADERS,
                 params={"collection": COLLECTION, "source": "note.md"})


def chunks(markdown):
    return list(loaders.by_headings([(1, markdown)]))


def test_references_are_skipped():
    result = chunks("## Intro\nHello\n## References\nSmith 2020")
    assert [c["section"] for c in result] == ["Intro"]


def test_table_stays_whole():
    rows = "".join(f"|item {i}|{'x' * 100}|\n" for i in range(10))
    result = chunks(f"## Data\nTable 2 Costs\n\n|Name|Note|\n|---|---|\n{rows}")
    table = [c for c in result if "|item 0|" in c["content"]]
    assert len(table) == 1
    assert "|item 9|" in table[0]["content"]


def test_wrong_key_is_rejected(client):
    response = client.get("/documents", params={"collection": COLLECTION},
                          headers={"x-api-key": "wrong"})
    assert response.status_code == 401


def test_upload_list_delete(client):
    upload = client.post("/documents", headers=HEADERS, data={"collection": COLLECTION},
                         files={"file": ("note.md", b"## Leave\nTwelve days.")})
    assert upload.status_code == 200

    listed = client.get("/documents", headers=HEADERS, params={"collection": COLLECTION})
    assert listed.json()["documents"] == [{"source": "note.md", "chunks": 1}]

    target = {"collection": COLLECTION, "source": "note.md"}
    assert client.delete("/documents", headers=HEADERS, params=target).status_code == 200
    assert client.delete("/documents", headers=HEADERS, params=target).status_code == 404