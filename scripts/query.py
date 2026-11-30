"""Ask a question: retrieve chunks from the vector store and answer with a local model, on the CPU.

Usage (from the repository root, with the virtual environment active and Ollama running):
    python scripts/query.py "How do I configure a static IP address?"
    python scripts/query.py "..." --model phi4-mini --top-k 6
    python scripts/query.py "..." --model qwen3.5:4b --think off
    python scripts/query.py "..." --closed-book        # no retrieval: the model answers alone

The answer is streamed as it is written, then the chunks it was given are listed (cosine
distance, file, page; * marks chunks the answer cites) with a timing summary. Settings not
given on the command line come from the config. Nothing is written to disk.
Build the store first with: python scripts/ingest.py --reset
"""

from __future__ import annotations

import argparse
import sys

from local_rag_pipeline.config import ConfigError, load_config
from local_rag_pipeline.embeddings import EmbeddingError, OllamaEmbedder
from local_rag_pipeline.generation.generator import GenerationError, OllamaGenerator
from local_rag_pipeline.generation.rag import RagResult, answer
from local_rag_pipeline.vector_store import VectorStore, VectorStoreError, store_exists

THINK = {"on": True, "off": False}


def main() -> int:
    parser = argparse.ArgumentParser(description="Answer a question from the documents with a local model.")
    parser.add_argument("question", help="the question, in quotes")
    parser.add_argument("--model", help="Ollama model tag (default: generation.model in the config)")
    parser.add_argument("--top-k", type=int, help="chunks to retrieve (default: retrieval.top_k in the config)")
    parser.add_argument("--think", choices=["on", "off"],
                        help="thinking mode for models that have one, e.g. off for qwen3.5 (default: config)")
    parser.add_argument("--closed-book", action="store_true",
                        help="skip retrieval and send the question alone (baseline)")
    parser.add_argument("--config", default="configs/default.yaml")
    args = parser.parse_args()

    # Chunk text and answers can contain characters a Windows console code page can't show; never crash on them.
    sys.stdout.reconfigure(errors="replace")
    if not args.question.strip():
        print("The question is empty.")
        return 1

    try:
        cfg = load_config(args.config)
    except ConfigError as exc:
        print(exc)
        return 1
    top_k = cfg.retrieval.top_k if args.top_k is None else args.top_k
    if top_k < 1:
        print("--top-k must be at least 1")
        return 1

    overrides = {}
    if args.model:
        overrides["model"] = args.model
    if args.think:
        overrides["think"] = THINK[args.think]
    generator = OllamaGenerator.from_config(cfg, **overrides)
    embedder = OllamaEmbedder(cfg.ingest.embedding_model, host=cfg.ollama.host, num_gpu=cfg.ollama.num_gpu)

    store = None
    if not args.closed_book:
        if not store_exists(cfg.vector_store.persist_dir):
            print(f"No vector store found at {cfg.vector_store.persist_dir}. "
                  f"Build it first with:  python scripts/ingest.py --reset")
            return 1
        try:
            store = VectorStore(cfg.vector_store.persist_dir, cfg.vector_store.collection, cfg.ingest.embedding_model)
            empty = store.count() == 0
        except VectorStoreError as exc:
            print(exc)
            return 1
        if empty:
            print("The vector store is empty. Build it first with:  python scripts/ingest.py --reset")
            return 1

    think = "model default" if generator.think is None else ("on" if generator.think else "off")
    mode = "closed-book (no retrieval)" if args.closed_book else f"top-k {top_k}"
    print(f"Question   {args.question.strip()}")
    print(f"Model      {generator.model} | think {think} | {mode} | num_gpu={generator.num_gpu}")
    print()

    streamed = []

    def show(text: str) -> None:
        streamed.append(text)
        print(text, end="", flush=True)

    try:
        result = answer(args.question, embedder, store, generator, top_k=top_k,
                        closed_book=args.closed_book, on_token=show)
    except (EmbeddingError, GenerationError, ValueError) as exc:
        print(f"\n{exc}" if streamed else exc)   # start on a new line only if part of an answer was shown
        return 1
    print("\n")

    print_sources(result)
    print_timings(result)
    return 0


def print_sources(result: RagResult) -> None:
    if result.closed_book:
        return
    print("Sources    (* = cited in the answer)")
    cited = set(result.cited)
    for s in result.sources:
        mark = "*" if s.number in cited else " "
        print(f"  {mark}[{s.number}] {s.distance:.2f}  {s.file}, p. {s.page}")
    if result.not_found:
        print("  The model found no answer in these chunks.")
    print()


def print_timings(result: RagResult) -> None:
    g = result.generation
    retrieval_s = (result.retrieval_ms or 0) / 1000
    retrieval = "skipped (closed-book)" if result.retrieval_ms is None else (
        f"{result.retrieval_ms:.0f} ms (embed {result.embed_ms:.0f} + search {result.search_ms:.0f})")
    load = f" (includes {g.load_s:.1f} s model load)" if g.load_s >= 0.5 else ""

    print("Timing")
    print(f"  model          {g.model}")
    print(f"  retrieval      {retrieval}")
    print(f"  TTFT           {fmt(g.ttft_s, '{:.2f} s')}{load}")
    print(f"  prefill        {fmt(g.prefill_tps, '{:.1f} tok/s')}")
    print(f"  generation     {fmt(g.gen_tps, '{:.1f} tok/s')} | {fmt(g.words_per_s, '{:.1f} words/s')}")
    print(f"  tokens         prompt {g.prompt_tokens} | answer {g.answer_tokens} ({g.answer_words} words)")
    print(f"  total          {retrieval_s + g.total_s:.2f} s")

    if g.hit_max_tokens:
        print("\nNote: the answer was cut off at generation.max_tokens.")
    if g.thinking_chars:
        print(f"\nNote: the model also produced {g.thinking_chars} characters of thinking, "
              "counted in its generation time. Use --think off for comparable timings.")


def fmt(value: float | None, pattern: str) -> str:
    return "n/a" if value is None else pattern.format(value)


if __name__ == "__main__":
    sys.exit(main())
