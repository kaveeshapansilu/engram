"""Embedding providers and the small amount of vector math the engine needs.

Engram does not ship a hosted provider or a model downloader. A caller passes an
object that implements ``EmbeddingProvider``, and the engine stores one vector per
memory and model. The hashing provider is deterministic, dependency-free and
useful for tests and as a lexical baseline. It is not a semantic model.
"""

from __future__ import annotations

import hashlib
import importlib
import math
import re
import sys
import unicodedata
from array import array
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from engram.errors import EmbeddingError, StorageError
from engram.models import (
    validate_dimensions,
    validate_embedding_revision,
    validate_model_id,
    validate_provider_id,
)

DEFAULT_HASHING_DIMENSIONS = 512
DEFAULT_NGRAM_SIZE = 3
DEFAULT_RRF_K = 60
MAX_PROVIDER_BATCH = 256
VECTOR_SCORE_ERROR_BOUND = 1e-3
_NP: Any | None = None
_NP_CHECKED = False
_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Minimal contract for a vector backend.

    The provider owns model choice, batching and credentials. Engram owns storage
    and never calls a network provider on its own.
    """

    @property
    def model(self) -> str:
        """Stable identifier used to partition stored vectors."""
        ...

    @property
    def dimensions(self) -> int:
        """Number of floats every returned vector must contain."""
        ...

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        """Return one vector per input text, in the same order."""
        ...


class CallableEmbeddingProvider:
    """Adapt any ``texts -> vectors`` callable to the provider protocol.

    This is the escape hatch for SDKs and local models. Keep the callable's
    credentials and network policy in the caller's code, not in Engram.
    """

    def __init__(
        self,
        *,
        model: str,
        dimensions: int,
        embed: Callable[[Sequence[str]], Sequence[Sequence[float]]],
        provider: str | None = None,
        revision: str = "1",
    ) -> None:
        self._model = validate_model_id(model)
        self._dimensions = validate_dimensions(dimensions)
        if not callable(embed):
            raise ValueError("embed must be callable")
        self._embed = embed
        self._provider = validate_provider_id(provider or model)
        self._revision = validate_embedding_revision(revision)

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def revision(self) -> str:
        return self._revision

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        return self._embed(texts)


class SentenceTransformerEmbeddingProvider:
    """Optional local semantic embeddings through sentence-transformers.

    The dependency is intentionally optional. Install ``engram-memory[semantic]``
    and pass a model name. Downloads are off by default: set ``allow_download=True``
    once, then keep it false in offline or production environments.

    The wrapper does not pick a default model for you. Model quality, license and
    download size are application decisions, not storage decisions.
    """

    def __init__(
        self,
        model_name: str,
        *,
        provider: str = "sentence-transformers",
        revision: str = "1",
        device: str | None = None,
        batch_size: int = 32,
        allow_download: bool = False,
        cache_folder: str | None = None,
    ) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        if (
            not isinstance(batch_size, int)
            or isinstance(batch_size, bool)
            or not 1 <= batch_size <= MAX_PROVIDER_BATCH
        ):
            raise ValueError(f"batch_size must be an integer between 1 and {MAX_PROVIDER_BATCH}")
        if not isinstance(allow_download, bool):
            raise ValueError("allow_download must be a boolean")
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers is not installed; install engram-memory[semantic]"
            ) from exc
        try:
            self._model = SentenceTransformer(
                model_name,
                device=device,
                cache_folder=cache_folder,
                local_files_only=not allow_download,
            )
            dimension_method = getattr(self._model, "get_embedding_dimension", None)
            if dimension_method is None:
                dimension_method = self._model.get_sentence_embedding_dimension
            dimensions = dimension_method()
        except Exception as exc:
            raise EmbeddingError(
                f"could not load sentence-transformers model {model_name!r}: {exc}"
            ) from exc
        if not isinstance(dimensions, int):
            raise EmbeddingError("sentence-transformers returned no embedding dimension")
        self._dimensions = validate_dimensions(dimensions)
        self._identifier = f"st:{model_name}"
        self._provider = validate_provider_id(provider)
        self._revision = validate_embedding_revision(revision)
        self._batch_size = batch_size

    @property
    def model(self) -> str:
        return self._identifier

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def revision(self) -> str:
        return self._revision

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        inputs = list(texts)
        if any(not isinstance(text, str) for text in inputs):
            raise EmbeddingError("embedding input must be text")
        try:
            vectors = self._model.encode(
                inputs,
                batch_size=self._batch_size,
                normalize_embeddings=True,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError("sentence-transformers inference failed") from exc
        return [list(map(float, vector)) for vector in vectors]


class HashingEmbeddingProvider:
    """Feature hashing over words and character n-grams.

    It is deterministic across processes, needs no model files and gives hybrid
    retrieval something real to fuse. It can match typos and short morphological
    variants. It does not understand synonyms, so do not mistake it for a semantic
    embedding model.
    """

    def __init__(
        self,
        *,
        dimensions: int = DEFAULT_HASHING_DIMENSIONS,
        ngram_size: int = DEFAULT_NGRAM_SIZE,
        model: str | None = None,
    ) -> None:
        self._dimensions = validate_dimensions(dimensions)
        if (
            not isinstance(ngram_size, int)
            or isinstance(ngram_size, bool)
            or not 1 <= ngram_size <= 8
        ):
            raise ValueError("ngram_size must be an integer between 1 and 8")
        self._ngram_size = ngram_size
        self._model = (
            validate_model_id(model)
            if model is not None
            else f"engram-hash-v{ngram_size}-{dimensions}"
        )
        self._provider = "engram-hash"
        self._revision = f"v{ngram_size}"

    @property
    def model(self) -> str:
        return self._model

    @property
    def provider(self) -> str:
        return self._provider

    @property
    def revision(self) -> str:
        return self._revision

    @property
    def dimensions(self) -> int:
        return self._dimensions

    def embed(self, texts: Sequence[str]) -> Sequence[Sequence[float]]:
        vectors: list[tuple[float, ...]] = []
        for text in texts:
            if not isinstance(text, str):
                raise EmbeddingError("embedding input must be text")
            vectors.append(self._embed_one(text))
        return vectors

    def _embed_one(self, text: str) -> tuple[float, ...]:
        normalized = unicodedata.normalize("NFKC", text).casefold()
        tokens = _WORD_RE.findall(normalized)
        features: list[tuple[str, float]] = [(f"w:{token}", 1.0) for token in tokens]
        for token in tokens:
            padded = f"^{token}$"
            for index in range(max(0, len(padded) - self._ngram_size + 1)):
                gram = padded[index : index + self._ngram_size]
                features.append((f"g:{gram}", 0.35))
        if not features:
            # Punctuation and symbols still get a stable bucket instead of a
            # zero vector that cosine similarity cannot use.
            features.append((f"raw:{normalized}", 1.0))

        bucket = [0.0] * self._dimensions
        for feature, weight in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self._dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            bucket[index] += sign * weight
        if not any(bucket):
            bucket[0] = 1.0
        return normalize_vector(bucket, self._dimensions)


def normalize_vector(values: Sequence[float], dimensions: int) -> tuple[float, ...]:
    """Validate a provider vector and scale it to unit length."""
    vector: list[float] = []
    for value in values:
        if isinstance(value, bool):
            raise EmbeddingError("embedding vector must contain numbers, not booleans")
        try:
            number = float(value)
        except (TypeError, ValueError) as exc:
            raise EmbeddingError("embedding vector must contain numbers") from exc
        if not math.isfinite(number):
            raise EmbeddingError("embedding vector contains a non-finite value")
        vector.append(number)
    if len(vector) != dimensions:
        raise EmbeddingError(f"expected {dimensions} dimensions, got {len(vector)}")
    magnitude_squared = math.sumprod(vector, vector)
    if magnitude_squared <= 0.0:
        raise EmbeddingError("embedding vector has zero magnitude")
    magnitude = math.sqrt(magnitude_squared)
    return tuple(value / magnitude for value in vector)


def pack_vector(vector: Sequence[float]) -> bytes:
    """Store vectors as little-endian float32 so files move between machines."""
    try:
        packed = array("f", vector)
    except (OverflowError, TypeError, ValueError) as exc:
        raise EmbeddingError("embedding vector cannot be stored as float32") from exc
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes()


def unpack_vector(blob: bytes, dimensions: int) -> tuple[float, ...]:
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise StorageError("stored embedding is not a byte string")
    raw = bytes(blob)
    if len(raw) != dimensions * 4:
        raise StorageError(f"stored embedding has {len(raw)} bytes, expected {dimensions * 4}")
    values = array("f")
    values.frombytes(raw)
    if sys.byteorder != "little":
        values.byteswap()
    return tuple(values)


def dot_from_blob(vector: Sequence[float], blob: bytes, dimensions: int) -> float:
    """Dot product against a stored float32 blob without materializing a tuple.

    Stored vectors are unit length by construction, so this is cosine similarity
    for engine queries. A length check stays here because a corrupted row should
    fail loudly, not return a random score.
    """
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise StorageError("stored embedding is not a byte string")
    if len(blob) != dimensions * 4:
        raise StorageError(f"stored embedding has {len(blob)} bytes, expected {dimensions * 4}")
    if sys.byteorder != "little":
        return math.sumprod(vector, unpack_vector(blob, dimensions))
    # memoryview.cast avoids one allocation per row on the common little-endian
    # path. The scan is linear, so that overhead is the difference between
    # usable and annoying.
    return math.sumprod(vector, memoryview(blob).cast("f"))


def stored_vector_similarity(
    vector: Sequence[float],
    blob: bytes,
    dimensions: int,
) -> float | None:
    """Return cosine similarity, or None when a stored vector is unusable.

    Embeddings are derived data. A corrupt row should be skipped and reported,
    not turn every recall in the tenant into a storage failure.
    """
    try:
        if len(blob) != dimensions * 4:
            return None
        score = math.sumprod(vector, memoryview(blob).cast("f"))
    except (StorageError, TypeError, ValueError):
        return None
    if not math.isfinite(score):
        return None
    return max(-1.0, min(1.0, score))


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("vectors must have the same dimensions")
    left_norm = math.sqrt(math.sumprod(left, left))
    right_norm = math.sqrt(math.sumprod(right, right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    similarity = math.sumprod(left, right) / (left_norm * right_norm)
    return max(-1.0, min(1.0, similarity))


def numpy_available() -> bool:
    """Whether the optional acceleration module can be imported.

    Numpy is not a core dependency. It is imported on first use so a lexical-only
    process does not pay the import cost.
    """
    return _numpy() is not None


def _numpy() -> Any | None:
    global _NP, _NP_CHECKED
    if not _NP_CHECKED:
        _NP_CHECKED = True
        try:
            _NP = importlib.import_module("numpy")
        except ImportError:
            _NP = None
    return _NP


def batch_dot_scores(
    vector: Sequence[float],
    blobs: Sequence[bytes],
    dimensions: int,
) -> list[float] | None:
    """Score several stored float32 vectors in one matrix-vector product.

    Returns None when numpy is unavailable. The scores are float32 approximations
    of ``stored_vector_similarity``; callers that need the stored ranking must
    re-score the shortlisted rows with the canonical path. The difference is
    bounded by float32 accumulation error over ``dimensions`` terms, well below
    ``VECTOR_SCORE_ERROR_BOUND`` for unit vectors.
    """
    np = _numpy()
    if np is None:
        return None
    if not blobs:
        return []
    expected = dimensions * 4
    for blob in blobs:
        if len(blob) != expected:
            raise ValueError("stored embedding has the wrong byte length")
    # Vectors are packed little-endian float32 by ``pack_vector``.
    joined = b"".join(bytes(blob) for blob in blobs)
    matrix = np.frombuffer(joined, dtype="<f4").reshape(len(blobs), dimensions)
    query = np.asarray(vector, dtype="<f4")
    return [float(score) for score in matrix @ query]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]],
    *,
    k: int = DEFAULT_RRF_K,
    weights: Sequence[float] | None = None,
) -> dict[str, float]:
    """Fuse ranked id lists without pretending their scores share a scale.

    A ranking with weight 0 is ignored. Weights are a blunt way to say one
    retriever is more trustworthy; they are not calibrated probabilities.
    """
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if weights is None:
        ranking_weights = [1.0] * len(rankings)
    else:
        if len(weights) != len(rankings):
            raise ValueError("weights must match the number of rankings")
        ranking_weights = []
        for weight in weights:
            if (
                not isinstance(weight, (int, float))
                or isinstance(weight, bool)
                or not math.isfinite(float(weight))
                or float(weight) < 0.0
            ):
                raise ValueError("weights must be finite non-negative numbers")
            ranking_weights.append(float(weight))
    scores: dict[str, float] = {}
    for ranking, weight in zip(rankings, ranking_weights, strict=True):
        if weight == 0.0:
            continue
        seen: set[str] = set()
        rank = 0
        for memory_id in ranking:
            if memory_id in seen:
                continue
            seen.add(memory_id)
            rank += 1
            scores[memory_id] = scores.get(memory_id, 0.0) + weight / (k + rank)
    return scores
