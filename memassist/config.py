"""Settings for the long-term memory assistant.

Every knob is an environment variable with a working default, so the whole stack
runs with no configuration at all: embedded PostgreSQL under the data directory,
Chroma next to it, and a scripted model client when no API key is present.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_MODEL = "claude-opus-5"
DEFAULT_EFFORT = "high"

#: Fact importance is a 0..1 score; these bound the decay machinery.
DEFAULT_HALF_LIFE_DAYS = 30.0
DEFAULT_RETIRE_BELOW = 0.15
DEFAULT_PIN_ABOVE = 0.85
DEFAULT_RETRIEVAL_K = 8


def _env_str(name: str, default: str) -> str:
    value = os.environ.get(name)
    return default if value is None or not value.strip() else value.strip()


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    """Resolved configuration for one process."""

    data_dir: Path
    pg_dsn: str | None
    chroma_dir: Path
    embedder: str
    live: bool
    model: str
    effort: str
    half_life_days: float
    retire_below: float
    pin_above: float
    retrieval_k: int

    @property
    def pg_data_dir(self) -> Path:
        """Cluster directory for the embedded server (unused when `pg_dsn` is set)."""
        return self.data_dir / "pgdata"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)


def load_settings(**overrides: object) -> Settings:
    """Build settings from the environment, with optional keyword overrides.

    A `.env` file in the working directory is honoured but never overrides
    variables already exported in the environment.
    """
    load_dotenv(override=False)

    data_dir = Path(_env_str("MEMASSIST_DATA_DIR", "data")).expanduser()
    chroma_raw = os.environ.get("MEMASSIST_CHROMA_DIR", "").strip()
    chroma_dir = Path(chroma_raw).expanduser() if chroma_raw else data_dir / "chroma"

    dsn = os.environ.get("MEMASSIST_PG_DSN", "").strip() or None

    embedder = _env_str("MEMASSIST_EMBEDDER", "minilm").lower()
    if embedder not in {"minilm", "hash"}:
        raise ValueError(f"MEMASSIST_EMBEDDER must be 'minilm' or 'hash', got {embedder!r}")

    settings = Settings(
        data_dir=data_dir,
        pg_dsn=dsn,
        chroma_dir=chroma_dir,
        embedder=embedder,
        live=_env_flag("MEMASSIST_LIVE"),
        model=_env_str("MEMASSIST_MODEL", DEFAULT_MODEL),
        effort=_env_str("MEMASSIST_EFFORT", DEFAULT_EFFORT),
        half_life_days=_env_float("MEMASSIST_HALF_LIFE_DAYS", DEFAULT_HALF_LIFE_DAYS),
        retire_below=_env_float("MEMASSIST_RETIRE_BELOW", DEFAULT_RETIRE_BELOW),
        pin_above=_env_float("MEMASSIST_PIN_ABOVE", DEFAULT_PIN_ABOVE),
        retrieval_k=_env_int("MEMASSIST_RETRIEVAL_K", DEFAULT_RETRIEVAL_K),
    )

    if overrides:
        from dataclasses import replace

        settings = replace(settings, **overrides)  # type: ignore[arg-type]

    if settings.half_life_days <= 0:
        raise ValueError("MEMASSIST_HALF_LIFE_DAYS must be positive")
    if settings.retrieval_k <= 0:
        raise ValueError("MEMASSIST_RETRIEVAL_K must be positive")

    return settings
