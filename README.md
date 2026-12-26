# RAG Service

Upload Markdown, text or PDF files into a collection and ask questions about them.

## Run
    docker start ragdb
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    export GEMINI_API_KEY=your-key
    export RAG_API_KEY=any-long-secret-you-choose
    uvicorn app.main:app --reload

Open http://127.0.0.1:8000/docs. Put RAG_API_KEY in the x-api-key field.

## Evaluate
    python -m evals.run
