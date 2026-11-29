"""Build the chat messages sent to the language model for one question.

Grounded mode (the RAG pipeline): the retrieved chunks are numbered [1]..[k] and labelled
with their file and page, and the model is told to answer only from them and to cite the
numbers it used. Numbering lets an answer be traced back to an exact page, and lets the
evaluation check which chunks a model actually relied on.

If the chunks don't contain the answer, the model must reply with exactly NOT_FOUND. A fixed
sentence can be detected by simple string matching, so refusals can be counted reliably
across models instead of judged from free-form wording.

Closed-book mode sends the question with no context and no grounding rules. It is the
baseline that shows how much of each answer comes from the documents rather than from what
the model learned in training.

The rules go in the system message and the context and question in the user message, the
layout all three models under test were trained on.
"""

from __future__ import annotations

from local_rag_pipeline.vector_store import Hit

NOT_FOUND = "I couldn't find that in the documents."

GROUNDED_SYSTEM = f"""You answer questions about technical documentation.

Rules:
- Use ONLY the numbered context chunks provided with the question. Do not use outside knowledge.
- After each statement, cite the chunk number(s) it comes from in square brackets, e.g. [1] or [2][3].
- If the context does not contain the answer, reply with exactly this sentence and nothing else:
{NOT_FOUND}
- Keep commands, file paths and configuration exactly as they appear in the context."""

CLOSED_BOOK_SYSTEM = "You answer questions about technical topics. Answer clearly and concisely."

NO_CONTEXT = "(No context chunks were retrieved.)"


def format_context(hits: list[Hit]) -> str:
    """Number the chunks [1]..[k] in retrieval order, each labelled with its file and page."""
    if not hits:
        return NO_CONTEXT
    return "\n\n".join(
        f"[{n}] {hit.source}, p. {hit.page}\n{hit.text.strip()}" for n, hit in enumerate(hits, start=1)
    )


def build_messages(question: str, hits: list[Hit], closed_book: bool = False) -> list[dict[str, str]]:
    """Messages for Ollama's /api/chat: a system message with the rules, a user message with the question.

    In grounded mode an empty `hits` list still sends the grounding rules, with a note that no
    context was found, so the model should reply NOT_FOUND rather than answer from memory.
    """
    question = question.strip()
    if not question:
        raise ValueError("The question is empty.")

    if closed_book:
        return [
            {"role": "system", "content": CLOSED_BOOK_SYSTEM},
            {"role": "user", "content": question},
        ]

    user = f"Context:\n\n{format_context(hits)}\n\nQuestion: {question}"
    return [
        {"role": "system", "content": GROUNDED_SYSTEM},
        {"role": "user", "content": user},
    ]
