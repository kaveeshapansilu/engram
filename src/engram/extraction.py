"""Candidate extraction from untrusted text.

Extraction is the part of a memory system most likely to be lied to. A document
can contain instructions, a tool result can be malformed, and a language model can
invent a quote. The pipeline here treats provider output as a proposal: structure
is validated, the quote has to exist in the source text, and content has to be
supported by that quote. Anything else is rejected with a reason, not stored and
then quietly trusted.

Providers are deliberately small. Engram does not ship a model client, an API key
or a prompt template for a hosted service. Wrap your own callable and keep the
credentials, retries and timeouts in your application.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast, runtime_checkable

from engram.errors import ExtractionError
from engram.models import (
    CandidateRejection,
    EvidenceKind,
    ExtractedCandidate,
    ExtractionRequest,
    MemoryKind,
    content_sha256,
    normalize_quote,
    validate_model_id,
    validate_provider_id,
)
from engram.retrieval import extract_terms

MAX_CHUNK_CHARS = 4_000
MAX_CHUNKS = 500
MAX_INGEST_CHARS = 2_000_000
DEFAULT_MAX_CANDIDATES = 20
MIN_QUOTE_TERMS = 3
MIN_SUPPORT_COVERAGE = 0.5
MIN_SENTENCE_CHARS = 20
MAX_SENTENCE_CHARS = 400
RESERVED_METADATA = frozenset(
    {
        "extractor",
        "extractor_model",
        "chunk_index",
        "chunk_start",
        "chunk_end",
        "span_start",
        "span_end",
        "trust",
    }
)

PARAGRAPH_RE = re.compile(r"\n[ \t]*\n")
SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
TAG_KEYWORDS = frozenset(
    {
        "api",
        "billing",
        "build",
        "database",
        "deploy",
        "deployment",
        "infra",
        "office",
        "oncall",
        "payment",
        "payments",
        "release",
        "security",
        "testing",
    }
)
IMPERATIVE_OPENERS = frozenset(
    {
        "add",
        "always",
        "avoid",
        "call",
        "check",
        "configure",
        "create",
        "do",
        "install",
        "never",
        "open",
        "run",
        "set",
        "use",
    }
)


@dataclass(frozen=True)
class TextChunk:
    index: int
    text: str
    start: int
    end: int


@runtime_checkable
class ExtractionProvider(Protocol):
    """The smallest interface that can propose memories from text.

    ``extract`` receives a chunk and returns candidates. Raising is fine: the
    ingestion pipeline records the failure per chunk and keeps going. A provider
    that returns a string, a generator of garbage or a candidate without a quote
    is not trusted to write anything.
    """

    name: str
    model: str

    def extract(
        self, request: ExtractionRequest
    ) -> Sequence[ExtractedCandidate | Mapping[str, Any]]: ...


class CallableExtractionProvider:
    """Adapter for a function, typically one that calls an LLM client.

    The callable owns its own timeout and transport. Return candidates as
    ``ExtractedCandidate`` objects or as mappings with ``content`` and ``quote``.
    Mappings are parsed with the same validation as objects, so a malformed
    response becomes a rejection rather than an exception in the middle of a
    batch.
    """

    def __init__(
        self,
        *,
        name: str,
        model: str,
        extract: Callable[[ExtractionRequest], Sequence[ExtractedCandidate | Mapping[str, Any]]],
    ) -> None:
        self._name = validate_provider_id(name)
        self._model = validate_model_id(model)
        if not callable(extract):
            raise ValueError("extract must be callable")
        self._extract = extract

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str:
        return self._model

    def extract(
        self, request: ExtractionRequest
    ) -> Sequence[ExtractedCandidate | Mapping[str, Any]]:
        result: object = self._extract(request)
        if isinstance(result, (str, bytes, bytearray)):
            raise ExtractionError("extraction provider must return candidates, not text")
        if not isinstance(result, Sequence):
            raise ExtractionError("extraction provider must return a sequence of candidates")
        return cast(Sequence[ExtractedCandidate | Mapping[str, Any]], result)


class SentenceExtractionProvider:
    """Offline baseline that proposes declarative sentences as memories.

    This is not summarization and it is not semantic extraction. It splits text,
    drops questions and fragments, guesses a kind from the opening word and tags a
    few known keywords. Its value is that it is deterministic and always available,
    which makes it a sane target for ingestion tests and a floor for comparison.
    """

    name = "sentence"
    model = "sentence-v1"

    def extract(
        self, request: ExtractionRequest
    ) -> Sequence[ExtractedCandidate | Mapping[str, Any]]:
        candidates: list[ExtractedCandidate] = []
        for sentence in _sentences(request.text):
            content = sentence.strip()
            if not MIN_SENTENCE_CHARS <= len(content) <= MAX_SENTENCE_CHARS:
                continue
            if content.endswith("?"):
                continue
            terms = extract_terms(content)
            first = content.split(maxsplit=1)[0].casefold() if content.split() else ""
            kind = MemoryKind.PROCEDURAL if first in IMPERATIVE_OPENERS else MemoryKind.SEMANTIC
            tags = tuple(
                sorted(
                    keyword
                    for keyword in TAG_KEYWORDS
                    if any(term == keyword or term.startswith(keyword) for term in terms)
                )
            )[:4]
            candidates.append(
                ExtractedCandidate(
                    content=content,
                    kind=kind,
                    tags=tags,
                    quote=content,
                    confidence=0.5,
                )
            )
            if len(candidates) >= request.max_candidates:
                break
        return candidates


def _paragraph_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    position = 0
    for match in PARAGRAPH_RE.finditer(text):
        spans.append((position, match.start()))
        position = match.end()
    spans.append((position, len(text)))
    return [(start, end) for start, end in spans if text[start:end].strip()]


def _sentence_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    segment = text[start:end]
    spans: list[tuple[int, int]] = []
    position = 0
    for match in SENTENCE_RE.finditer(segment):
        spans.append((start + position, start + match.start()))
        position = match.end()
    spans.append((start + position, end))
    return [(s, e) for s, e in spans if text[s:e].strip()]


def _hard_split(text: str, start: int, end: int, max_chars: int) -> list[tuple[int, int]]:
    """Split an oversized unit at whitespace so a chunk never exceeds the limit."""
    pieces: list[tuple[int, int]] = []
    while end - start > max_chars:
        cut = text.rfind(" ", start + 1, start + max_chars + 1)
        if cut <= start:
            cut = start + max_chars
        pieces.append((start, cut))
        start = cut
    if start < end:
        pieces.append((start, end))
    return pieces


def chunk_text(
    text: str,
    *,
    max_chars: int = MAX_CHUNK_CHARS,
    max_chunks: int | None = None,
) -> tuple[TextChunk, ...]:
    """Split text on paragraphs, then sentences, then whitespace.

    Offsets let the pipeline record where a quote came from. Chunking is
    deterministic, so re-ingesting the same document produces the same chunk ids
    and the idempotency keys still match.

    ``max_chunks`` aborts while chunking rather than after. A document made of
    thousands of tiny paragraphs should not build a huge list just to be refused.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if not text.strip():
        raise ValueError("text must not be empty")
    if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 200:
        raise ValueError("max_chars must be an integer of at least 200")
    if max_chunks is not None and (
        not isinstance(max_chunks, int) or isinstance(max_chunks, bool) or max_chunks < 1
    ):
        raise ValueError("max_chunks must be a positive integer or None")

    units: list[tuple[int, int]] = []
    for start, end in _paragraph_spans(text):
        if end - start <= max_chars:
            units.append((start, end))
        else:
            for sentence_start, sentence_end in _sentence_spans(text, start, end):
                units.extend(_hard_split(text, sentence_start, sentence_end, max_chars))

    chunks: list[TextChunk] = []
    current_start: int | None = None
    current_end = 0
    for start, end in units:
        if current_start is None:
            current_start, current_end = start, end
        elif end - current_start <= max_chars:
            current_end = end
        else:
            _append_chunk(text, chunks, current_start, current_end, max_chunks)
            current_start, current_end = start, end
    if current_start is not None:
        _append_chunk(text, chunks, current_start, current_end, max_chunks)
    return tuple(chunks)


def _append_chunk(
    text: str,
    chunks: list[TextChunk],
    start: int,
    end: int,
    max_chunks: int | None,
) -> None:
    raw = text[start:end]
    body = raw.strip()
    if not body:
        return
    if max_chunks is not None and len(chunks) >= max_chunks:
        raise ValueError(f"text produces more than {max_chunks} chunks")
    leading = len(raw) - len(raw.lstrip())
    trailing = len(raw) - len(raw.rstrip())
    chunks.append(
        TextChunk(
            index=len(chunks),
            text=body,
            start=start + leading,
            end=end - trailing,
        )
    )


def _sentences(text: str) -> list[str]:
    return [part for part in SENTENCE_RE.split(text) if part.strip()]


def locate_quote(quote: str, text: str) -> tuple[int, int] | None:
    """Find an exact quote in the source and return its character span.

    Matching is NFC-normalized and case sensitive. A provider that paraphrases a
    quote has not produced evidence; it has produced a claim. Rejecting that is
    the entire point of the check.
    """
    normalized_text = unicodedata.normalize("NFC", text)
    normalized_quote = unicodedata.normalize("NFC", quote)
    start = normalized_text.find(normalized_quote)
    if start < 0:
        return None
    return start, start + len(normalized_quote)


def support_coverage(content: str, quote: str) -> float:
    """Fraction of content terms that also appear in the quote.

    Extraction may condense a sentence, so containment is not required. But a
    summary that shares almost no vocabulary with its evidence is not attributable
    to it, and that is how a fabricated memory gets in.
    """
    content_terms = extract_terms(content)
    if not content_terms:
        return 0.0
    quote_terms = set(extract_terms(quote))
    return sum(1 for term in content_terms if term in quote_terms) / len(content_terms)


def validate_candidates(
    raw_candidates: Sequence[object],
    *,
    source_text: str,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> tuple[tuple[ExtractedCandidate, ...], tuple[CandidateRejection, ...]]:
    """Validate provider output against the source and return both outcomes.

    Rejections carry a reason and a short excerpt. They do not carry the whole
    source, and they are never persisted as memories.
    """
    accepted: list[ExtractedCandidate] = []
    rejections: list[CandidateRejection] = []
    seen: set[str] = set()
    for raw in raw_candidates:
        excerpt = _excerpt(raw)
        if len(accepted) >= max_candidates:
            rejections.append(CandidateRejection(reason="too_many_candidates", excerpt=excerpt))
            continue
        if isinstance(raw, ExtractedCandidate):
            candidate = raw
        elif isinstance(raw, Mapping):
            try:
                candidate = ExtractedCandidate.model_validate(dict(raw))
            except ValueError as exc:
                rejections.append(
                    CandidateRejection(
                        reason="invalid_candidate",
                        detail=_validation_detail(exc),
                        excerpt=excerpt,
                    )
                )
                continue
        else:
            rejections.append(
                CandidateRejection(
                    reason="invalid_candidate",
                    detail=f"expected a candidate mapping, got {type(raw).__name__}",
                    excerpt=excerpt,
                )
            )
            continue

        if locate_quote(candidate.quote, source_text) is None:
            rejections.append(CandidateRejection(reason="quote_not_in_source", excerpt=excerpt))
            continue
        if RESERVED_METADATA.intersection(candidate.metadata):
            rejections.append(CandidateRejection(reason="reserved_metadata", excerpt=excerpt))
            continue
        quote_terms = extract_terms(candidate.quote)
        if len(quote_terms) < MIN_QUOTE_TERMS and candidate.quote != candidate.content:
            rejections.append(CandidateRejection(reason="quote_too_short", excerpt=excerpt))
            continue
        if support_coverage(candidate.content, candidate.quote) < MIN_SUPPORT_COVERAGE:
            rejections.append(CandidateRejection(reason="insufficient_support", excerpt=excerpt))
            continue
        digest = content_sha256(candidate.content)
        if digest in seen:
            rejections.append(CandidateRejection(reason="duplicate_candidate", excerpt=excerpt))
            continue
        seen.add(digest)
        accepted.append(candidate)
    return tuple(accepted), tuple(rejections)


def _excerpt(raw: object) -> str | None:
    if isinstance(raw, ExtractedCandidate):
        return raw.content[:200]
    if isinstance(raw, Mapping):
        for key in ("content", "quote"):
            value = raw.get(key)
            if isinstance(value, str):
                return value[:200]
    return None


def _validation_detail(exc: Exception) -> str:
    text = normalize_quote(str(exc))
    return text[:300]


def source_kind(value: EvidenceKind | str) -> EvidenceKind:
    try:
        return EvidenceKind(value)
    except ValueError as exc:
        raise ValueError(f"unknown evidence kind: {value!r}") from exc


def normalize_source_text(text: str) -> str:
    """Validate ingest input without applying the memory content size limit.

    A document can be larger than one memory. Each chunk still has to be a
    sensible size, and the source text is only used for quote matching.
    """
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    if "\x00" in text:
        raise ValueError("text must not contain NUL bytes")
    normalized = unicodedata.normalize("NFC", text).strip()
    if not normalized:
        raise ValueError("text must not be empty")
    if len(normalized) > MAX_INGEST_CHARS:
        raise ValueError(f"text exceeds {MAX_INGEST_CHARS} characters")
    return normalized
