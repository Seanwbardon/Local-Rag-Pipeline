"""Unit tests for the Ollama generator, run against a small fake Ollama server that streams answers."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from local_rag_pipeline.config import load_config
from local_rag_pipeline.generation.generator import GenerationError, OllamaGenerator

ANSWER_PARTS = ["Use ", "netplan ", "to set ", "it. [1]"]   # 6 words
FINAL = {
    "done": True,
    "done_reason": "stop",
    "load_duration": 1_000_000_000,          # 1 s
    "prompt_eval_count": 100,
    "prompt_eval_duration": 500_000_000,     # 0.5 s -> 200 tok/s
    "eval_count": 10,
    "eval_duration": 2_000_000_000,          # 2 s -> 5 tok/s, 3 words/s
}
THINK_DELAY = 0.05
MESSAGES = [{"role": "user", "content": "How do I set a static IP?"}]


class FakeOllama(BaseHTTPRequestHandler):
    """Behaves according to the model name, so each test can pick a scenario."""

    requests: list[dict] = []

    def log_message(self, *args):
        pass

    def _reply(self, code: int, body: dict):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(json.dumps(body).encode())

    def _stream(self, chunks: list[dict], delay_before: dict[int, float] | None = None):
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson")
        self.end_headers()
        for i, chunk in enumerate(chunks):
            if delay_before and i in delay_before:
                time.sleep(delay_before[i])
            self.wfile.write(json.dumps(chunk).encode() + b"\n")
            self.wfile.flush()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeOllama.requests.append(body)
        model = body["model"]
        content = [{"message": {"role": "assistant", "content": t}, "done": False} for t in ANSWER_PARTS]

        if model == "missing":
            return self._reply(404, {"error": f"model '{model}' not found"})
        if model == "no-thinking" and "think" in body:
            return self._reply(400, {"error": f'"{model}" does not support thinking'})
        if model == "thinker":
            thinking = [{"message": {"role": "assistant", "content": "", "thinking": "Hmm, netplan."}, "done": False}]
            return self._stream(thinking + content + [FINAL], delay_before={1: THINK_DELAY})
        if model == "broken":
            return self._stream(content[:1] + [{"error": "model runner has unexpectedly stopped"}])
        if model == "no-done":
            return self._stream(content)
        if model == "rambler":
            return self._stream(content + [{**FINAL, "done_reason": "length"}])
        if model == "silent":
            return self._stream([{**FINAL, "eval_count": 0, "eval_duration": 0}])
        return self._stream(content + [FINAL])


@pytest.fixture
def host():
    FakeOllama.requests = []
    server = HTTPServer(("127.0.0.1", 0), FakeOllama)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()


# --------------------------------------------------------------------------- request

def test_request_sends_config_options_and_is_cpu_only(host):
    gen = OllamaGenerator("llama3.2:3b", host=host, num_ctx=2048, temperature=0.2, seed=7,
                          max_tokens=300, keep_alive="5m")
    gen.generate(MESSAGES)
    sent = FakeOllama.requests[0]
    assert sent["stream"] is True and sent["messages"] == MESSAGES
    assert sent["keep_alive"] == "5m"
    assert sent["options"] == {"num_gpu": 0, "num_ctx": 2048, "num_predict": 300, "temperature": 0.2, "seed": 7}


def test_think_is_only_sent_when_set(host):
    OllamaGenerator("llama3.2:3b", host=host).generate(MESSAGES)
    OllamaGenerator("qwen3.5:4b", host=host, think=False).generate(MESSAGES)
    assert "think" not in FakeOllama.requests[0]
    assert FakeOllama.requests[1]["think"] is False


def test_from_config_uses_settings_and_overrides(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "test.yaml").write_text(
        "ollama:\n  host: http://127.0.0.1:9\n  num_gpu: 0\n"
        "ingest:\n  source_dir: data/raw\n  chunk_size: 500\n  chunk_overlap: 70\n  embedding_model: all-minilm\n"
        "vector_store:\n  persist_dir: chroma_db\n"
        "generation:\n  model: llama3.2:3b\n  max_tokens: 256\n  keep_alive: \"2m\"\n",
        encoding="utf-8",
    )
    gen = OllamaGenerator.from_config(load_config(tmp_path / "test.yaml"), model="phi4-mini", think=False)
    assert (gen.model, gen.host, gen.max_tokens, gen.keep_alive, gen.think) == (
        "phi4-mini", "http://127.0.0.1:9", 256, "2m", False)


# --------------------------------------------------------------------------- answer and timings

def test_streamed_pieces_join_into_the_answer_and_reach_on_token(host):
    seen = []
    result = OllamaGenerator("llama3.2:3b", host=host).generate(MESSAGES, on_token=seen.append)
    assert seen == ANSWER_PARTS
    assert result.answer == "Use netplan to set it. [1]"
    assert result.model == "llama3.2:3b"


def test_speeds_and_counts_come_from_ollamas_counters(host):
    result = OllamaGenerator("llama3.2:3b", host=host).generate(MESSAGES)
    assert result.prompt_tokens == 100 and result.answer_tokens == 10
    assert result.prefill_tps == pytest.approx(200.0)
    assert result.gen_tps == pytest.approx(5.0)
    assert result.load_s == pytest.approx(1.0)


def test_words_per_second_uses_generation_time(host):
    result = OllamaGenerator("llama3.2:3b", host=host).generate(MESSAGES)
    assert result.answer_words == 6   # "Use netplan to set it. [1]"
    assert result.words_per_s == pytest.approx(3.0)


def test_ttft_and_total_are_measured(host):
    result = OllamaGenerator("llama3.2:3b", host=host).generate(MESSAGES)
    assert result.ttft_s is not None and 0 <= result.ttft_s <= result.total_s


def test_thinking_text_is_not_counted_as_the_first_token(host):
    seen = []
    result = OllamaGenerator("thinker", host=host).generate(MESSAGES, on_token=seen.append)
    assert result.ttft_s >= THINK_DELAY
    assert result.thinking_chars == len("Hmm, netplan.")
    assert "Hmm" not in result.answer and seen == ANSWER_PARTS


def test_answer_cut_off_at_max_tokens_is_flagged(host):
    assert OllamaGenerator("rambler", host=host).generate(MESSAGES).hit_max_tokens is True
    assert OllamaGenerator("llama3.2:3b", host=host).generate(MESSAGES).hit_max_tokens is False


def test_no_answer_gives_none_not_a_crash(host):
    result = OllamaGenerator("silent", host=host).generate(MESSAGES)
    assert result.answer == "" and result.ttft_s is None
    assert result.gen_tps is None and result.words_per_s is None


# --------------------------------------------------------------------------- errors

def test_missing_model_gives_clear_message(host):
    with pytest.raises(GenerationError, match="ollama pull missing"):
        OllamaGenerator("missing", host=host).generate(MESSAGES)


def test_ollama_not_running_gives_clear_message():
    with pytest.raises(GenerationError, match="Is it running"):
        OllamaGenerator("llama3.2:3b", host="http://127.0.0.1:9", timeout=2).generate(MESSAGES)


def test_think_on_a_model_without_thinking_gives_a_hint(host):
    with pytest.raises(GenerationError, match="Leave 'think' unset"):
        OllamaGenerator("no-thinking", host=host, think=True).generate(MESSAGES)


def test_error_in_the_middle_of_the_stream_is_raised(host):
    with pytest.raises(GenerationError, match="unexpectedly stopped"):
        OllamaGenerator("broken", host=host).generate(MESSAGES)


def test_stream_without_done_message_is_an_error(host):
    with pytest.raises(GenerationError, match="without a final 'done'"):
        OllamaGenerator("no-done", host=host).generate(MESSAGES)
