# Local-Rag-Pipeline

**Local RAG on Consumer CPUs: A Feasibility and Benchmarking Study**

Final Year Project (BSc Software Development for AI and Cloud Computing).
**Author:** Seán Bardon · **Supervisor:** Roger Young · **Submission:** April 2027

## Overview

Retrieval-Augmented Generation (RAG) usually depends on cloud LLM APIs or a dedicated GPU. Both cost money and raise privacy concerns. This project looks at whether **quantized Small Language Models (SLMs)** running **only on a consumer CPU** can deliver acceptable RAG performance with no cost and with no data leaving the machine.

It delivers:

1. **A fully local RAG pipeline.** Document ingestion, vector storage and model inference all run on one machine using open-source tools.
2. **An automated benchmarking suite.** It measures hardware cost (time to first token, tokens per second, peak RAM) and answer quality (Faithfulness, Answer Relevancy, Context Precision) for each model and quantization level.
3. **A decision matrix.** It sets out the trade-off between quantization level, speed, memory and accuracy.

### Research question

> Can 4-bit and 8-bit quantized SLMs deliver acceptable RAG accuracy and responsiveness on CPU-only consumer hardware, and how does quantization level trade off speed and memory against answer quality?

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[Source documents] --> B[Loader]
        B --> C[Text splitter<br/>~500-token chunks]
        C --> D[Embedding model<br/>all-MiniLM-L6-v2]
        D --> E[(ChromaDB<br/>local vector store)]
    end

    subgraph Query
        Q[User question] --> QE[Embed query]
        QE --> R[Top-k retrieval]
        E --> R
        R --> P[Prompt builder]
        P --> L[Ollama<br/>quantized SLM, CPU only]
        L --> O[Answer + sources]
    end

    subgraph Evaluation
        M[Profiler<br/>TTFT · TPS · peak RAM] -.wraps.-> R
        M -.wraps.-> L
        O --> X[RAGAS evaluator]
        M --> Y[(Results CSV)]
        X --> Y
    end
```

| Component | Technology | Why it was chosen |
|---|---|---|
| Orchestration | LangChain | Widely used RAG framework with integrations for every other component |
| Vector store | ChromaDB | Lightweight, embedded and runs locally without a server |
| Embeddings | all-MiniLM-L6-v2 | Small (~80 MB), fast on CPU, strong retrieval baseline |
| Inference | Ollama (llama.cpp / GGUF) | Simple local serving of quantized models |
| Models under test | Llama 3.2 3B, Phi-4-mini | Modern models small enough for 16 GB RAM |
| Quantization | Q4_K_M, Q8_0 | Common 4-bit and 8-bit GGUF formats |
| Evaluation | RAGAS | Reproducible, automated accuracy metrics |
| Profiling | psutil, time.perf_counter | Low-overhead RAM and latency measurement |

## Repository structure

```
├── configs/            # YAML experiment configs (model, quantization, chunking, top-k)
├── data/
│   ├── raw/            # Source documents (downloaded, not committed)
│   ├── processed/      # Intermediate artefacts (not committed)
│   └── eval/           # Evaluation question set with reference answers (committed)
├── docs/diagrams/      # UML and architecture diagrams
├── results/            # Benchmark run logs (raw runs not committed)
├── scripts/            # Command-line entry points (ingest, query, benchmark)
├── src/local_rag_pipeline/
│   ├── ingest/         # Loading, chunking, embedding, storage
│   ├── retrieval/      # Vector search
│   ├── generation/     # Prompting and Ollama inference
│   ├── benchmark/      # Hardware and latency profiling
│   └── evaluation/     # RAGAS accuracy scoring
└── tests/              # Unit and functional tests (pytest)
```

## Getting started

**Requirements:** Python 3.11, [Ollama](https://ollama.com), Git.

```bash
git clone <repo-url>
cd Local-Rag-Pipeline

python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1   |   macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

ollama pull llama3.2:3b
ollama pull all-minilm        # embedding model used for ingestion
```

Usage instructions for later stages will be added as each one is completed.

### Ingest the documents

Download the *Ubuntu Server documentation* PDF ("Current PDF" at
https://documentation.ubuntu.com/server) and save it as `data/raw/ubuntu-server-guide.pdf`.
The link always serves the latest version, so to reproduce the results, check the file's
SHA-256 against the one recorded in [docs/decisions.md](docs/decisions.md) (D5).

With Ollama running and the virtual environment active:

```bash
python scripts/ingest.py --reset                          # build the store from scratch
python scripts/ingest.py                                  # add or update chunks only
python scripts/ingest.py --config configs/other.yaml --reset   # use different settings
```

This loads the documents, splits them into chunks (settings in `configs/default.yaml`),
embeds them on the CPU with `all-minilm` and stores them in `chroma_db/`. Use `--reset`
whenever the documents, chunk settings or embedding model change. Each run prints a summary
and saves it, with a full copy of its settings, to `results/ingest/`.

### Ask a question

With the store built and Ollama running:

```bash
python scripts/query.py "How do I configure a static IP address?"
python scripts/query.py "..." --model phi4-mini --top-k 6        # another model, more chunks
python scripts/query.py "..." --model qwen3.5:4b --think off     # thinking off, as in the benchmarks
python scripts/query.py "..." --closed-book                       # no retrieval: the model answers alone
python scripts/search.py "..."                                    # retrieval only: show the chunks
```

The question is embedded, the closest chunks are retrieved and the model answers from them
alone, on the CPU. The answer streams as it is written and cites the chunks it used as [1],
[2], and so on. If the chunks don't contain the answer, the model replies exactly
"I couldn't find that in the documents." Below the answer, the script lists each chunk's
cosine distance, file and page (`*` marks the ones the answer cites) and a timing summary:
retrieval time, time to first token, prompt processing and generation speed (tokens and
words per second), token counts and total time. Settings not given on the command line come
from `configs/default.yaml`; pull any other model first (e.g. `ollama pull phi4-mini`).
Nothing is written to disk. The prompt design is explained in
[docs/decisions.md](docs/decisions.md) (D12).

## Test environment

All benchmarks run CPU-only. GPU offload is turned off (`num_gpu: 0`) so results reflect hardware with no GPU.

| Machine | CPU | RAM | GPU (disabled for benchmarks) |
|---|---|---|---|
| Desktop | AMD Ryzen 5 3600 (6C/12T, 3.6 GHz) | 16 GB DDR4-2400 | GTX 1050 Ti 4 GB |
| Laptop | AMD Ryzen 3 5425U (4C/8T, 2.7 GHz) | 8 GB DDR4-3200 | Integrated Radeon (shared memory) |

The two machines represent two hardware tiers: a mid-range desktop with 16 GB of RAM and an entry-level laptop with 8 GB.

## Development workflow

- `main` holds stable, demo-ready code only. It is protected, and changes reach it only through pull requests.
- `develop` is the integration branch.
- `feature/<name>` branches hold individual pieces of work and are merged into `develop` through pull requests.
- Milestones are tagged on `main` (for example `v0.1-demo1`).
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).

## Project status

- [x] Repository scaffolding
- [x] CPU-only inference proof of concept
- [x] Ingestion pipeline (chunking, embedding, ChromaDB)
- [x] Retrieval and generation chain
- [ ] Profiling harness (TTFT, TPS, peak RAM)
- [ ] Evaluation dataset with reference answers
- [ ] RAGAS accuracy evaluation
- [ ] Benchmark runs across all model/quantization configurations
- [ ] Analysis and decision matrix

## Key references

[1] P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," in *Proc. NeurIPS*, 2020, arXiv:2005.11401.
[2] S. Es, J. James, L. Espinosa-Anke, and S. Schockaert, "RAGAS: Automated Evaluation of Retrieval Augmented Generation," 2023, arXiv:2309.15217.
[3] Microsoft, "Phi-4-Mini Technical Report: Compact yet Powerful Multimodal Language Models via Mixture-of-LoRAs," 2025, arXiv:2503.01743.
[4] Meta, "Llama 3.2 Model Card," Hugging Face, 2024.
