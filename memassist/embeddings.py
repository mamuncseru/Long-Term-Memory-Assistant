"""Embedders for the semantic tier.

Two implementations behind one interface: a local MiniLM model for real use, and
a deterministic hashing embedder that needs no model download and returns the
same vectors on every machine and every run — which is what makes the memory
tests reproducible.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import TYPE_CHECKING, Protocol, Sequence

if TYPE_CHECKING:
    from memassist.config import Settings

_TOKEN_RE = re.compile(r"[a-z0-9']+")

#: Words that carry no signal about *what* a memory is about. The hashing
#: embedder ignores them; without this, "tell me about the dog" is dominated by
#: "tell", "me", "about" and "the", and matches whichever memory happens to
#: share the most filler.
STOPWORDS = frozenset(
    """a an the and or but if then than that this these those of to in on at for with
    about from by as is are was were be been being am do does did done have has had
    i me my mine you your yours he him his she her hers it its we us our ours they
    them their theirs what which who whom whose when where why how all any both each
    few more most other some such no nor not only own same so too very can will just
    would should could ought im ive id dont doesnt didnt tell remind know remember
    again also there here""".split()
)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    """Tokens that say what the text is about.

    Falls back to every token when a string is nothing but filler, so short
    utterances still get a usable vector.
    """
    tokens = tokenize(text)
    meaningful = [token for token in tokens if token not in STOPWORDS]
    return meaningful or tokens


class Embedder(Protocol):
    """Turns text into vectors. Implementations must be stateless per call."""

    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        # An empty or all-stopword string would otherwise produce a zero vector,
        # which makes cosine distance undefined. Park it on a fixed axis instead.
        vector = [0.0] * len(vector)
        vector[0] = 1.0
        return vector
    return [value / norm for value in vector]


class HashEmbedder:
    """Signed feature hashing over word tokens.

    Deterministic across processes (blake2b, not Python's salted `hash`), so
    similarity between two texts depends only on the words they share.
    """

    name = "hash"

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def _embed_one(self, text: str) -> list[float]:
        vector = [0.0] * self.dim
        for token in content_tokens(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        return _normalize(vector)

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]


class MiniLMEmbedder:
    """Chroma's bundled all-MiniLM-L6-v2 ONNX model, loaded on first use."""

    name = "minilm"
    dim = 384

    def __init__(self) -> None:
        self._function = None

    def _ensure_loaded(self):
        if self._function is None:
            from chromadb.utils import embedding_functions

            # Downloads the model once into the user cache, then runs locally.
            self._function = embedding_functions.DefaultEmbeddingFunction()
        return self._function

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        function = self._ensure_loaded()
        return [list(map(float, vector)) for vector in function(list(texts))]


def build_embedder(settings: Settings) -> Embedder:
    if settings.embedder == "hash":
        return HashEmbedder()
    if settings.embedder == "minilm":
        return MiniLMEmbedder()
    raise ValueError(f"unknown embedder: {settings.embedder!r}")


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(a * a for a in left))
    right_norm = math.sqrt(sum(b * b for b in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    return dot / (left_norm * right_norm)
