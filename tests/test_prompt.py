"""Unit tests for the prompt builder (no Ollama needed)."""

import pytest

from local_rag_pipeline.generation.prompt import (
    CLOSED_BOOK_SYSTEM,
    GROUNDED_SYSTEM,
    NO_CONTEXT,
    NOT_FOUND,
    build_messages,
    format_context,
)
from local_rag_pipeline.vector_store import Hit

HITS = [
    Hit(id="guide.pdf:p12:c0", text="Netplan sets static addresses.", source="guide.pdf", page=12, distance=0.2),
    Hit(id="guide.pdf:p40:c3", text="  ufw enables the firewall.  ", source="guide.pdf", page=40, distance=0.3),
    Hit(id="notes.md:p1:c0", text="SSH keys go in ~/.ssh.", source="notes.md", page=1, distance=0.5),
]


def test_chunks_are_numbered_in_retrieval_order():
    context = format_context(HITS)
    positions = [context.index(f"[{n}]") for n in (1, 2, 3)]
    assert positions == sorted(positions)
    assert "[4]" not in context


def test_each_chunk_is_labelled_with_file_and_page():
    context = format_context(HITS)
    assert "[1] guide.pdf, p. 12\nNetplan sets static addresses." in context
    assert "[2] guide.pdf, p. 40\nufw enables the firewall." in context
    assert "[3] notes.md, p. 1\n" in context


def test_grounded_messages_have_rules_then_context_and_question():
    system, user = build_messages("  How do I set a static IP?  ", HITS)
    assert system == {"role": "system", "content": GROUNDED_SYSTEM}
    assert user["role"] == "user"
    assert user["content"].startswith("Context:\n\n[1] guide.pdf, p. 12")
    assert user["content"].endswith("Question: How do I set a static IP?")


def test_not_found_instruction_is_given_word_for_word():
    system = build_messages("q", HITS)[0]["content"]
    assert NOT_FOUND == "I couldn't find that in the documents."
    assert NOT_FOUND in system
    assert "ONLY" in system and "cite" in system


def test_empty_context_keeps_the_rules_and_says_nothing_was_found():
    system, user = build_messages("q", [])
    assert system["content"] == GROUNDED_SYSTEM
    assert NO_CONTEXT in user["content"]
    assert "[1]" not in user["content"]


def test_closed_book_sends_only_the_question():
    system, user = build_messages("How do I set a static IP?", HITS, closed_book=True)
    assert system["content"] == CLOSED_BOOK_SYSTEM
    assert NOT_FOUND not in system["content"]
    assert user["content"] == "How do I set a static IP?"


def test_empty_question_is_rejected():
    with pytest.raises(ValueError, match="empty"):
        build_messages("   ", HITS)
