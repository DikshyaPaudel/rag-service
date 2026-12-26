import os
import secrets
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Form, Header, HTTPException, UploadFile
from pydantic import BaseModel, Field

from . import followup, llm, loaders, store

MAX_BYTES = 10 * 1024 * 1024


@asynccontextmanager
async def lifespan(app):
    store.setup()
    yield


app = FastAPI(title="RAG Service", lifespan=lifespan)


def check_key(x_api_key: str = Header("")):
    expected = os.getenv("RAG_API_KEY", "")
    if not expected or not secrets.compare_digest(x_api_key.encode(), expected.encode()):
        raise HTTPException(401, "Invalid API key")


class Query(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    collection: str
    top_k: int = Field(3, ge=1, le=10)


@app.post("/documents", dependencies=[Depends(check_key)])
def add_document(file: UploadFile, collection: str = Form(...)):
    name = Path(file.filename or "").name
    suffix = Path(name).suffix.lower()
    if suffix not in loaders.LOADERS:
        raise HTTPException(400, "Upload a .md, .txt or .pdf file")
    data = file.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File is larger than 10 MB")
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / f"upload{suffix}"
        path.write_bytes(data)
        try:
            added = store.add_file(path, collection, source=name)
        except ValueError as e:
            raise HTTPException(400, str(e))
    return {"source": name, "chunks_added": added}


@app.post("/search", dependencies=[Depends(check_key)])
def search(query: Query):
    return {"results": store.search(query.question, query.collection, query.top_k)}


class Message(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class Ask(Query):
    history: list[Message] = Field(default_factory=list, max_length=20)


@app.post("/ask", dependencies=[Depends(check_key)])
def ask(query: Ask):
    question = followup.standalone(query.question, [m.model_dump() for m in query.history])
    chunks = store.search(question, query.collection, query.top_k)
    if not chunks:
        return {"answer": "I don't know.", "searched_for": question, "sources": []}
    return {
        "answer": llm.answer(question, chunks),
        "searched_for": question,
        "sources": [{k: c[k] for k in ("source", "section", "page")} for c in chunks],
    }


@app.get("/documents", dependencies=[Depends(check_key)])
def list_documents(collection: str):
    return {"documents": store.list_files(collection)}

@app.delete("/documents", dependencies=[Depends(check_key)])
def delete_document(collection: str, source: str):
    removed = store.delete_file(collection, source)
    if not removed:
        raise HTTPException(404, "No such document")
    return {"source": source, "chunks_removed": removed}
@app.post("/agent", dependencies=[Depends(check_key)])
def agent_ask(query: Query):
    from . import agent

    return agent.run(query.question, query.collection)
