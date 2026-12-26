"""Turn a follow-up like "and how many quotations?" into a full question."""
from . import llm


def standalone(question, history):
    if not history:
        return question
    talk = "\n".join(f"{m['role']}: {m['content'][:500]}" for m in history[-6:])
    prompt = (
        "Rewrite the last question so it makes sense on its own, using the "
        "conversation for missing details. If it is already complete or starts a "
        "new topic, return it unchanged. Do not answer it. Return only the question."
        f"\n\nCONVERSATION:\n{talk}\n\nLAST QUESTION: {question}"
    )
    reply = llm.retry(lambda: llm.client().models.generate_content(
        model=llm.ANSWER_MODEL, contents=prompt)).text
    return (reply or "").strip() or question