"""The RAG chain: question -> retrieved chunks -> local model answer with its sources.

Joins the three stages built separately: retrieval (retrieval.search), the prompt
(generation.prompt) and the language model (generation.generator). Each stage is passed in
rather than created here, so the chain can be tested with fakes and the benchmark can reuse
one loaded embedder, store and generator across many questions.

Closed-book mode skips retrieval completely and sends only the question. It is the baseline
for measuring how much of an answer comes from the documents rather than from the model's
training (D5), so it must not touch the embedder or the vector store at all.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

from local_rag_pipeline.generation.generator import Generation
from local_rag_pipeline.generation.prompt import NOT_FOUND, build_messages
from local_rag_pipeline.retrieval.search import search
from local_rag_pipeline.vector_store import Hit

CITATION = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class Source:
    number: int        # the [n] the chunk was given in the prompt
    file: str
    page: int
    distance: float    # cosine distance to the question: lower = closer in meaning


@dataclass
class RagResult:
    question: str
    answer: str
    generation: Generation                 # the model's timings and token counts
    sources: list[Source] = field(default_factory=list)
    closed_book: bool = False
    embed_ms: float | None = None          # None in closed-book mode (no retrieval)
    search_ms: float | None = None

    @property
    def retrieval_ms(self) -> float | None:
        """Time to embed the question and search the store."""
        if self.embed_ms is None or self.search_ms is None:
            return None
        return self.embed_ms + self.search_ms

    @property
    def not_found(self) -> bool:
        """True if the model gave the fixed 'not found' reply (and nothing else)."""
        return self.answer.strip() == NOT_FOUND

    @property
    def cited(self) -> list[int]:
        """Chunk numbers the answer cites, in first-cited order. Numbers with no matching chunk are left out."""
        valid = {s.number for s in self.sources}
        seen: list[int] = []
        for n in (int(m) for m in CITATION.findall(self.answer)):
            if n in valid and n not in seen:
                seen.append(n)
        return seen


def answer(question: str, embedder, store, generator, top_k: int = 4, closed_book: bool = False,
           on_token: Callable[[str], None] | None = None) -> RagResult:
    """Answer `question` from the documents (or from the model alone when `closed_book`).

    `embedder` needs `embed_query(text)`, `store` needs `search(vector, top_k)` and
    `generator` needs `generate(messages, on_token)` returning a Generation.
    `on_token` is called with each piece of answer text as it streams in.
    """
    question = question.strip()
    if not question:
        raise ValueError("The question is empty.")

    hits: list[Hit] = []
    embed_ms = search_ms = None
    if not closed_book:
        retrieved = search(question, embedder, store, top_k=top_k)
        hits, embed_ms, search_ms = retrieved.hits, retrieved.embed_ms, retrieved.search_ms

    generation = generator.generate(build_messages(question, hits, closed_book=closed_book), on_token=on_token)

    return RagResult(
        question=question,
        answer=generation.answer.strip(),
        generation=generation,
        sources=[Source(n, h.source, h.page, h.distance) for n, h in enumerate(hits, start=1)],
        closed_book=closed_book,
        embed_ms=embed_ms,
        search_ms=search_ms,
    )
