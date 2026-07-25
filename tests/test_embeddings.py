from __future__ import annotations

import subprocess
import sys

import pytest

from memassist.config import load_settings
from memassist.embeddings import (
    HashEmbedder,
    MiniLMEmbedder,
    build_embedder,
    cosine_similarity,
    tokenize,
)


def test_tokenize_lowercases_and_splits_on_punctuation():
    assert tokenize("The user's Dog, Rex!") == ["the", "user's", "dog", "rex"]


def test_hash_embedder_is_deterministic_within_a_process():
    embedder = HashEmbedder()

    first = embedder.embed(["the user lives in Lisbon"])
    second = embedder.embed(["the user lives in Lisbon"])

    assert first == second


def test_hash_embedder_is_deterministic_across_processes():
    """Uses blake2b rather than `hash()`, which Python salts per process."""
    script = (
        "from memassist.embeddings import HashEmbedder;"
        "print(HashEmbedder().embed(['stable vectors please'])[0][:4])"
    )
    runs = [
        subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True
        ).stdout
        for _ in range(2)
    ]

    assert runs[0] == runs[1]


def test_hash_embedder_vectors_are_unit_length():
    vector = HashEmbedder().embed(["some words here"])[0]

    assert cosine_similarity(vector, vector) == pytest.approx(1.0)


def test_hash_embedder_ranks_shared_vocabulary_higher():
    embedder = HashEmbedder()
    query = embedder.embed(["the user has a dog named Rex"])[0]
    related, unrelated = embedder.embed(
        ["the user has a dog", "quarterly revenue projections spreadsheet"]
    )

    assert cosine_similarity(query, related) > cosine_similarity(query, unrelated)


def test_hash_embedder_handles_empty_text():
    vector = HashEmbedder().embed([""])[0]

    assert cosine_similarity(vector, vector) == pytest.approx(1.0), "no zero vectors"


def test_hash_embedder_respects_configured_dimension():
    assert len(HashEmbedder(dim=64).embed(["x"])[0]) == 64


def test_embed_returns_one_vector_per_text():
    vectors = HashEmbedder().embed(["a", "b", "c"])

    assert len(vectors) == 3
    assert HashEmbedder().embed([]) == []


def test_cosine_similarity_of_orthogonal_vectors_is_zero():
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [0.0, 1.0]) == 0.0


def test_build_embedder_selects_implementation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MEMASSIST_EMBEDDER", "hash")
    assert isinstance(build_embedder(load_settings()), HashEmbedder)

    monkeypatch.setenv("MEMASSIST_EMBEDDER", "minilm")
    assert isinstance(build_embedder(load_settings()), MiniLMEmbedder)


def test_minilm_model_is_not_loaded_until_first_use():
    embedder = MiniLMEmbedder()

    assert embedder._function is None
    assert embedder.embed([]) == [], "empty input must not trigger a model load"
    assert embedder._function is None
