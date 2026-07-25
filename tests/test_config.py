from __future__ import annotations

from pathlib import Path

import pytest

from memassist.config import DEFAULT_MODEL, load_settings


def test_defaults_are_usable_with_no_environment():
    settings = load_settings()

    assert settings.pg_dsn is None, "no DSN means the embedded server is used"
    assert settings.model == DEFAULT_MODEL
    assert settings.embedder == "minilm"
    assert settings.live is False
    assert settings.chroma_dir == settings.data_dir / "chroma"
    assert settings.pg_data_dir == settings.data_dir / "pgdata"


def test_chroma_dir_defaults_under_data_dir(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMASSIST_DATA_DIR", "/tmp/example-memassist")

    settings = load_settings()

    assert settings.data_dir == Path("/tmp/example-memassist")
    assert settings.chroma_dir == Path("/tmp/example-memassist/chroma")


def test_explicit_chroma_dir_wins(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMASSIST_DATA_DIR", "/tmp/example-memassist")
    monkeypatch.setenv("MEMASSIST_CHROMA_DIR", "/tmp/elsewhere")

    assert load_settings().chroma_dir == Path("/tmp/elsewhere")


@pytest.mark.parametrize("raw,expected", [("1", True), ("true", True), ("no", False), ("", False)])
def test_live_flag_parsing(monkeypatch: pytest.MonkeyPatch, raw: str, expected: bool):
    monkeypatch.setenv("MEMASSIST_LIVE", raw)

    assert load_settings().live is expected


def test_blank_dsn_is_treated_as_unset(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMASSIST_PG_DSN", "   ")

    assert load_settings().pg_dsn is None


def test_dsn_is_passed_through(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMASSIST_PG_DSN", "postgresql://user@host/db")

    assert load_settings().pg_dsn == "postgresql://user@host/db"


def test_rejects_unknown_embedder(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMASSIST_EMBEDDER", "word2vec")

    with pytest.raises(ValueError, match="MEMASSIST_EMBEDDER"):
        load_settings()


def test_rejects_non_numeric_half_life(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMASSIST_HALF_LIFE_DAYS", "soon")

    with pytest.raises(ValueError, match="MEMASSIST_HALF_LIFE_DAYS"):
        load_settings()


def test_rejects_non_positive_half_life(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMASSIST_HALF_LIFE_DAYS", "0")

    with pytest.raises(ValueError, match="must be positive"):
        load_settings()


def test_overrides_take_precedence_over_environment(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMASSIST_RETRIEVAL_K", "3")

    assert load_settings().retrieval_k == 3
    assert load_settings(retrieval_k=11).retrieval_k == 11


def test_ensure_dirs_creates_both_directories(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMASSIST_DATA_DIR", str(tmp_path / "state"))
    settings = load_settings()

    settings.ensure_dirs()

    assert settings.data_dir.is_dir()
    assert settings.chroma_dir.is_dir()
