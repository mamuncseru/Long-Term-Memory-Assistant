"""Shared test fixtures.

Tests never touch the developer's real data directory and never need an API key.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

#: Environment variables that would otherwise leak host configuration into tests.
_MANAGED_ENV = (
    "MEMASSIST_DATA_DIR",
    "MEMASSIST_PG_DSN",
    "MEMASSIST_CHROMA_DIR",
    "MEMASSIST_EMBEDDER",
    "MEMASSIST_LIVE",
    "MEMASSIST_MODEL",
    "MEMASSIST_EFFORT",
    "MEMASSIST_HALF_LIFE_DAYS",
    "MEMASSIST_RETIRE_BELOW",
    "MEMASSIST_PIN_ABOVE",
    "MEMASSIST_RETRIEVAL_K",
)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _MANAGED_ENV:
        monkeypatch.delenv(name, raising=False)
    # `load_dotenv` would otherwise read a developer .env into the test process.
    monkeypatch.setattr("memassist.config.load_dotenv", lambda *a, **k: False)


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from memassist.config import load_settings

    monkeypatch.setenv("MEMASSIST_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MEMASSIST_EMBEDDER", "hash")
    resolved = load_settings()
    resolved.ensure_dirs()
    return resolved


@pytest.fixture(autouse=True)
def _no_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert os.environ.get("ANTHROPIC_API_KEY") is None
