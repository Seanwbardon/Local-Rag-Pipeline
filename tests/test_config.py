"""Unit tests for the config loader (white-box)."""

from pathlib import Path

import pytest

from local_rag_pipeline.config import ConfigError, load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT = REPO_ROOT / "configs" / "default.yaml"

VALID = """
ingest:
  source_dir: data/raw
  chunk_size: 800
  chunk_overlap: 100
  embedding_model: all-minilm
vector_store:
  persist_dir: chroma_db
generation:
  model: llama3.2:3b
"""


def write(tmp_path: Path, text: str) -> Path:
    (tmp_path / "pyproject.toml").write_text("")  # marks tmp_path as the repo root
    (tmp_path / "configs").mkdir(exist_ok=True)
    path = tmp_path / "configs" / "test.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def test_default_config_loads():
    cfg = load_config(DEFAULT)
    assert cfg.ollama.num_gpu == 0, "the project is CPU-only"
    assert cfg.ingest.chunk_overlap < cfg.ingest.chunk_size


def test_defaults_fill_missing_optional_settings(tmp_path):
    cfg = load_config(write(tmp_path, VALID))
    assert cfg.retrieval.top_k == 4
    assert cfg.generation.temperature == 0.0
    assert cfg.ollama.num_gpu == 0


def test_relative_paths_resolve_from_repo_root(tmp_path):
    cfg = load_config(write(tmp_path, VALID))
    assert cfg.ingest.source_dir == tmp_path / "data" / "raw"
    assert cfg.benchmark.output_dir == tmp_path / "results"


def test_default_ollama_host_is_ipv4_not_localhost(tmp_path, monkeypatch):
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    cfg = load_config(write(tmp_path, VALID))  # VALID has no ollama section
    assert cfg.ollama.host == "http://127.0.0.1:11434"


def test_ollama_host_environment_variable_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "127.0.0.1:9999")
    cfg = load_config(write(tmp_path, VALID))
    assert cfg.ollama.host == "http://127.0.0.1:9999"


def test_missing_file_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")


def test_typo_in_setting_name_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="chunk_sise"):
        load_config(write(tmp_path, VALID.replace("chunk_size", "chunk_sise")))


def test_unknown_section_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="retreival"):
        load_config(write(tmp_path, VALID + "retreival:\n  top_k: 4\n"))


def test_missing_required_setting_is_reported(tmp_path):
    with pytest.raises(ConfigError, match="embedding_model"):
        load_config(write(tmp_path, VALID.replace("  embedding_model: all-minilm\n", "")))


def test_overlap_must_be_smaller_than_chunk(tmp_path):
    with pytest.raises(ConfigError, match="chunk_overlap must be smaller"):
        load_config(write(tmp_path, VALID.replace("chunk_overlap: 100", "chunk_overlap: 800")))


def test_all_problems_reported_together(tmp_path):
    bad = VALID.replace("chunk_size: 800", "chunk_size: -1") + "retrieval:\n  top_k: 0\n"
    with pytest.raises(ConfigError) as err:
        load_config(write(tmp_path, bad))
    assert "chunk_size" in str(err.value) and "top_k" in str(err.value)


def test_generation_defaults_for_new_settings(tmp_path):
    gen = load_config(write(tmp_path, VALID)).generation
    assert (gen.max_tokens, gen.keep_alive, gen.think) == (512, "10m", None)


@pytest.mark.parametrize("text, expected", [("true", True), ("false", False), ("off", False), ("", None)])
def test_think_accepts_true_false_or_empty(tmp_path, text, expected):
    cfg = load_config(write(tmp_path, VALID + f"  think: {text}\n"))
    assert cfg.generation.think is expected


def test_think_must_be_true_false_or_empty(tmp_path):
    with pytest.raises(ConfigError, match="generation.think"):
        load_config(write(tmp_path, VALID + "  think: maybe\n"))


@pytest.mark.parametrize("value", ['"10m"', '"30s"', '"1h"', '"0"', '"-1"'])
def test_keep_alive_accepts_durations(tmp_path, value):
    cfg = load_config(write(tmp_path, VALID + f"  keep_alive: {value}\n"))
    assert cfg.generation.keep_alive == value.strip('"')


@pytest.mark.parametrize("value", ['"ten minutes"', '"10x"', "10"])
def test_keep_alive_must_be_a_duration_string(tmp_path, value):
    with pytest.raises(ConfigError, match="generation.keep_alive"):
        load_config(write(tmp_path, VALID + f"  keep_alive: {value}\n"))


@pytest.mark.parametrize("value", ["0", "-5", "1.5", "true"])
def test_max_tokens_must_be_positive_whole_number(tmp_path, value):
    with pytest.raises(ConfigError, match="generation.max_tokens must be a positive"):
        load_config(write(tmp_path, VALID + f"  max_tokens: {value}\n"))


def test_max_tokens_must_leave_room_for_the_prompt(tmp_path):
    with pytest.raises(ConfigError, match="max_tokens must be smaller than generation.num_ctx"):
        load_config(write(tmp_path, VALID + "  num_ctx: 1024\n  max_tokens: 1024\n"))


def test_default_config_sets_new_generation_settings():
    gen = load_config(DEFAULT).generation
    assert gen.max_tokens < gen.num_ctx
    assert gen.keep_alive and gen.think in (None, True, False)


def test_to_dict_is_plain_data():
    data = load_config(DEFAULT).to_dict()
    assert isinstance(data["ingest"]["source_dir"], str)


def all_values(data):
    for value in data.values():
        yield from all_values(value) if isinstance(value, dict) else [value]


def test_to_dict_paths_are_relative_to_repo_root(tmp_path):
    data = load_config(write(tmp_path, VALID)).to_dict()
    assert data["ingest"]["source_dir"] == "data/raw"
    assert data["vector_store"]["persist_dir"] == "chroma_db"
    assert data["benchmark"]["output_dir"] == "results"
    assert data["source_file"] == "configs/test.yaml"


def test_to_dict_never_records_an_absolute_path(tmp_path):
    for cfg in (load_config(DEFAULT), load_config(write(tmp_path, VALID))):
        text = [v for v in all_values(cfg.to_dict()) if isinstance(v, str)]
        assert not any(Path(v).is_absolute() or ":\\" in v or "\\" in v for v in text), text
        assert str(cfg.root) not in " ".join(text)


def test_absolute_path_inside_repo_is_saved_relative(tmp_path):
    folder = (tmp_path / "stores" / "chroma").as_posix()
    cfg = load_config(write(tmp_path, VALID.replace("persist_dir: chroma_db", f"persist_dir: {folder}")))
    assert cfg.to_dict()["vector_store"]["persist_dir"] == "stores/chroma"


def test_path_outside_repo_is_saved_with_dot_dot(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    outside = (tmp_path / "elsewhere" / "db").as_posix()
    cfg = load_config(write(repo, VALID.replace("persist_dir: chroma_db", f"persist_dir: {outside}")))
    assert cfg.to_dict()["vector_store"]["persist_dir"] == "../elsewhere/db"