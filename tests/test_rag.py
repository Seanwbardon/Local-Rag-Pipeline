"""Unit tests for the RAG chain, with a fake embedder, store and generator (no Ollama or ChromaDB)."""

import pytest

from local_rag_pipeline.generation.generator import Generation
from local_rag_pipeline.generation.prompt import CLOSED_BOOK_SYSTEM, GROUNDED_SYSTEM, NOT_FOUND
from local_rag_pipeline.generation.rag import Source, answer
from local_rag_pipeline.vector_store import Hit


class FakeEmbedder:
    def __init__(self):
        self.calls = []

    def embed_query(self, text):
        self.calls.append(text)
        return [1.0, 0.0, 0.0]


class FakeStore:
    def __init__(self, hits):
        self.hits = hits
        self.asked = []

    def search(self, vector, top_k=4):
        self.asked.append(top_k)
        return self.hits[:top_k]


class FakeGenerator:
    """Records the messages it was given and streams a fixed reply."""

    def __init__(self, reply="Use netplan [1]. Then apply it [2][1]."):
        self.reply = reply
        self.messages = None

    def generate(self, messages, on_token=None):
        self.messages = messages
        for word in self.reply.split(" "):
            if on_token:
                on_token(word + " ")
        return Generation(
            model="fake", answer=f"  {self.reply}\n", ttft_s=0.5, load_s=0.0, prefill_tps=200.0,
            gen_tps=10.0, words_per_s=7.0, prompt_tokens=300, answer_tokens=20, total_s=2.5,
        )


HITS = [
    Hit(id="guide.pdf:p12:c0", text="Netplan sets static addresses.", source="guide.pdf", page=12, distance=0.21),
    Hit(id="guide.pdf:p13:c1", text="Run netplan apply.", source="guide.pdf", page=13, distance=0.34),
    Hit(id="guide.pdf:p99:c0", text="ufw enables the firewall.", source="guide.pdf", page=99, distance=0.58),
]


def run(question="How do I set a static IP?", reply=None, top_k=4, closed_book=False, hits=HITS, **kwargs):
    embedder, store = FakeEmbedder(), FakeStore(hits)
    generator = FakeGenerator(reply) if reply is not None else FakeGenerator()
    result = answer(question, embedder, store, generator, top_k=top_k, closed_book=closed_book, **kwargs)
    return result, embedder, store, generator


# --------------------------------------------------------------------------- grounded mode

def test_retrieved_chunks_are_sent_to_the_model():
    _, _, store, generator = run(top_k=2)
    system, user = generator.messages
    assert system["content"] == GROUNDED_SYSTEM
    assert "[1] guide.pdf, p. 12" in user["content"] and "[2] guide.pdf, p. 13" in user["content"]
    assert "[3]" not in user["content"]
    assert store.asked == [2]


def test_sources_match_the_chunks_sent_with_their_numbers():
    result, *_ = run()
    assert result.sources == [
        Source(1, "guide.pdf", 12, 0.21),
        Source(2, "guide.pdf", 13, 0.34),
        Source(3, "guide.pdf", 99, 0.58),
    ]


def test_answer_is_trimmed_and_timings_are_kept():
    result, *_ = run()
    assert result.answer == "Use netplan [1]. Then apply it [2][1]."
    assert result.generation.ttft_s == 0.5 and result.generation.words_per_s == 7.0
    assert result.embed_ms >= 0 and result.search_ms >= 0
    assert result.retrieval_ms == pytest.approx(result.embed_ms + result.search_ms)
    assert result.closed_book is False


def test_streamed_tokens_reach_on_token():
    seen = []
    run(reply="Use netplan [1].", on_token=seen.append)
    assert "".join(seen).strip() == "Use netplan [1]."


def test_question_is_trimmed_and_embedded():
    result, embedder, *_ = run(question="  static IP?  ")
    assert result.question == "static IP?"
    assert embedder.calls[-1] == "static IP?"


# --------------------------------------------------------------------------- citations and refusals

def test_cited_lists_valid_chunk_numbers_once_in_order():
    result, *_ = run(reply="Edit the file [2]. See [1] and [2]. Also [9].")
    assert result.cited == [2, 1]


def test_not_found_reply_is_detected():
    result, *_ = run(reply=NOT_FOUND)
    assert result.not_found is True
    assert result.cited == []


def test_ordinary_answer_is_not_a_refusal():
    result, *_ = run(reply=f"Use netplan [1]. {NOT_FOUND}")
    assert result.not_found is False


def test_empty_store_still_asks_the_model_with_grounding_rules():
    result, _, _, generator = run(hits=[], reply=NOT_FOUND)
    assert generator.messages[0]["content"] == GROUNDED_SYSTEM
    assert result.sources == [] and result.not_found


# --------------------------------------------------------------------------- closed-book mode

def test_closed_book_skips_retrieval_entirely():
    result, embedder, store, generator = run(closed_book=True, reply="Edit /etc/netplan.")
    assert embedder.calls == [] and store.asked == []
    assert generator.messages[0]["content"] == CLOSED_BOOK_SYSTEM
    assert generator.messages[1]["content"] == "How do I set a static IP?"
    assert result.sources == [] and result.closed_book is True


def test_closed_book_has_no_retrieval_timings():
    result, *_ = run(closed_book=True)
    assert result.embed_ms is None and result.search_ms is None and result.retrieval_ms is None


def test_empty_question_is_rejected_before_any_work():
    embedder, store, generator = FakeEmbedder(), FakeStore(HITS), FakeGenerator()
    with pytest.raises(ValueError, match="empty"):
        answer("   ", embedder, store, generator)
    assert embedder.calls == [] and generator.messages is None
