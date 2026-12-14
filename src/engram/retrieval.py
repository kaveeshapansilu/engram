"""Lexical query construction and transparent relevance scoring."""

from __future__ import annotations

import math
import re
import unicodedata
from datetime import datetime
from typing import Literal

from engram.errors import InvalidQueryError

WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
MAX_QUERY_TERMS = 32
RECENCY_HALF_LIFE_DAYS = 30.0

QueryMode = Literal["any", "all"]
RetrievalStrategy = Literal["lexical", "hybrid", "semantic"]


def extract_terms(text: str, *, limit: int | None = None) -> tuple[str, ...]:
    """Pull searchable words out of text.

    FTS5 has its own query grammar. Engram never passes user input to it directly;
    terms are extracted and quoted, so punctuation cannot turn into MATCH syntax.
    """
    terms: list[str] = []
    seen: set[str] = set()
    for match in WORD_RE.finditer(unicodedata.normalize("NFKC", text)):
        term = match.group(0).casefold()
        if term in seen:
            continue
        seen.add(term)
        terms.append(term)
        if limit is not None and len(terms) >= limit:
            break
    return tuple(terms)


def query_terms(query: str) -> tuple[str, ...]:
    if not isinstance(query, str):
        raise InvalidQueryError("query must be a string")
    terms = extract_terms(query, limit=MAX_QUERY_TERMS)
    if not terms:
        raise InvalidQueryError("query must contain at least one word or number")
    return terms


def uses_prefix_match(term: str) -> bool:
    # FTS5 keeps a run of CJK characters as one token, so a two-character
    # Japanese query needs a prefix match. Latin terms get the same treatment
    # once they are long enough that prefix noise is tolerable.
    return len(term) >= 3 or any(ord(char) >= 0x2E80 for char in term)


def term_matches(term: str, candidate: str) -> bool:
    return candidate == term or (uses_prefix_match(term) and candidate.startswith(term))


def exact_term_coverage(terms: tuple[str, ...], text: str) -> float:
    """Fraction of query terms that appear as whole tokens in the text.

    FTS5 prefix matching is useful for morphology and CJK, but it makes
    ``service42`` match ``service420``. A small exact-token boost keeps the
    literal match ahead without turning ranking into a second query language.
    """
    if not terms:
        return 0.0
    tokens = set(extract_terms(text, limit=10_000))
    return sum(1 for term in terms if term in tokens) / len(terms)


def _term_expression(term: str) -> str:
    return f'"{term}"*' if uses_prefix_match(term) else f'"{term}"'


def build_match_query(terms: tuple[str, ...], *, mode: QueryMode = "any") -> str:
    if not terms:
        raise InvalidQueryError("query must contain at least one term")
    operator = " AND " if mode == "all" else " OR "
    return operator.join(_term_expression(term) for term in terms)


def recency_factor(occurred_at: datetime, now: datetime) -> float:
    age_days = max(0.0, (now - occurred_at).total_seconds() / 86_400)
    return math.exp(-age_days / RECENCY_HALF_LIFE_DAYS)


def relevance_score(
    bm25_rank: float,
    *,
    importance: float,
    occurred_at: datetime,
    now: datetime,
) -> float:
    """Keep BM25 in charge, then let recency and importance break close calls.

    With the old fact still present and a new one equally relevant, the newer
    memory wins. Lexical relevance remains the dominant signal.
    """
    lexical = max(0.0, -bm25_rank)
    boost = 0.85 + 0.10 * recency_factor(occurred_at, now) + 0.05 * importance
    return lexical * boost
