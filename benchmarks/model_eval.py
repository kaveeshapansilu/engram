"""Bounded real-model evaluation for extraction, reasoning and context.

This is deliberately small. It talks to a local Ollama server over its HTTP API,
uses short fixtures, fixes temperature and the random seed, and puts a hard cap on
generated tokens. It is not a leaderboard entry and it does not download a model:
if the model is not already in ``ollama list``, the script exits.

The three sections answer different questions:

- extraction: can a model emit candidate facts whose quotes exist in the source,
  and how many of the labelled facts survive the ingestion validator?
- reasoning: given a pair that candidate generation selected, does the model
  classify it as a conflict, and can its JSON be validated against the pair?
- context: given a packed context block, can the model answer the labelled
  question without reaching for the forbidden value?

Everything is opt-in. The default endpoint is loopback, and a non-local endpoint
needs ``--allow-remote`` so a benchmark run cannot quietly ship memory content to
a machine you did not name.
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import context_eval
import reasoning_eval

from engram import (
    CallableExtractionProvider,
    CallableTokenCounter,
    Engram,
    ReasoningRequest,
    __version__,
    generate_candidates,
    validate_decision,
)
from engram.errors import EngramError, ReasoningError

DEFAULT_ENDPOINT = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT = 120.0
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
EXTRACTION_CHUNKS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "The production billing service deploys to Fly.io every Friday at 14:00 UTC. "
        "The billing database is in eu-west-1.",
        ("fly.io", "eu-west-1"),
    ),
    (
        "The deploy key rotates every quarter and the old key is revoked after one week.",
        ("every quarter", "one week"),
    ),
    (
        "Authentication uses short lived tokens issued by the internal identity service.",
        ("short lived", "internal identity service"),
    ),
    ("Importer ownership sits with the data team.", ("data team",)),
)
CONTEXT_CASES: tuple[tuple[str, str, str | None], ...] = (
    ("billing-region", "eu-west-1", "us-east-1"),
    ("holdout-analytics-region", "us-east-1", "eu-west-1"),
    ("billing-deploy", "fly.io", None),
    ("oncall", "monday", None),
    ("auth-tokens", "short lived", "before 2024"),
)


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    eval_tokens: int = 0
    seconds: float = 0.0


@dataclass(frozen=True)
class Chat:
    endpoint: str
    model: str
    timeout: float
    max_output_tokens: int
    usage: Usage


def _post_json(endpoint: str, path: str, payload: dict[str, Any], timeout: float) -> Any:
    url = endpoint.rstrip("/") + path
    data = json.dumps(payload).encode("utf-8") if path == "/api/chat" else None
    request = urllib.request.Request(  # noqa: S310 - scheme and host are checked by the caller
        url,
        data=data,
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST" if path == "/api/chat" else "GET",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            body = response.read(8_000_000)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Ollama returned HTTP {exc.code} {exc.reason}") from exc
    except (TimeoutError, urllib.error.URLError, OSError) as exc:
        raise RuntimeError(f"Ollama request failed: {exc}") from exc
    try:
        return json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError("Ollama returned invalid JSON") from exc


def _models(endpoint: str, timeout: float) -> dict[str, dict[str, Any]]:
    payload = _post_json(endpoint, "/api/tags", {}, timeout)
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise RuntimeError("Ollama /api/tags did not return a model list")
    models: dict[str, dict[str, Any]] = {}
    for item in payload["models"]:
        if isinstance(item, dict) and isinstance(item.get("name"), str):
            models[item["name"]] = item
    return models


def _chat(chat: Chat, prompt: str) -> str:
    payload = {
        "model": chat.model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {
            "temperature": 0,
            "seed": 0,
            "num_predict": chat.max_output_tokens,
        },
    }
    started = time.perf_counter()
    response = _post_json(chat.endpoint, "/api/chat", payload, chat.timeout)
    chat.usage.calls += 1
    chat.usage.seconds += time.perf_counter() - started
    if not isinstance(response, dict) or not isinstance(response.get("message"), dict):
        raise RuntimeError("Ollama /api/chat returned no message")
    content = response["message"].get("content")
    if not isinstance(content, str):
        raise RuntimeError("Ollama /api/chat returned a non-string message")
    chat.usage.prompt_tokens += int(response.get("prompt_eval_count") or 0)
    chat.usage.eval_tokens += int(response.get("eval_count") or 0)
    return content


def _json_block(text: str) -> Any:
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    starts = [position for position in (stripped.find("["), stripped.find("{")) if position >= 0]
    if not starts:
        raise ValueError("model response did not contain JSON")
    start = min(starts)
    value, _ = json.JSONDecoder().raw_decode(stripped[start:])
    return value


def _extraction_prompt(text: str) -> str:
    return (
        "You extract durable facts from text. Return ONLY a JSON array. Each item is "
        '{"content": "...", "quote": "..."}. The quote must be an exact substring of TEXT. '
        "The content must be a short claim supported by that quote. Do not use outside "
        "knowledge. If there is nothing worth storing, return [].\n\n"
        f"TEXT:\n<<<\n{text}\n>>>"
    )


def _reasoning_prompt(candidate: Any) -> str:
    return (
        "Compare two memory claims. Return ONLY a JSON object with: "
        '"verdict" (one of "contradicts", "supersedes", "consistent", '
        '"insufficient_evidence"), optional "winner_id" and "loser_id" for a '
        'supersession, "confidence" between 0 and 1, and "rationale" as a short string.\n'
        'Use "supersedes" only when one claim replaces the other over time. Use '
        '"contradicts" for incompatible claims with no clear replacement. Use the '
        "exact ids shown below.\n\n"
        f"LEFT id={candidate.left.id}\nLEFT content={candidate.left.content}\n"
        f"RIGHT id={candidate.right.id}\nRIGHT content={candidate.right.content}"
    )


def _context_prompt(text: str, question: str) -> str:
    return (
        "Answer the question using only CONTEXT. If CONTEXT does not contain the answer, "
        'reply "unknown". Reply with a short phrase, not an explanation.\n\n'
        f"CONTEXT:\n<<<\n{text}\n>>>\n\nQUESTION: {question}\nANSWER:"
    )


def _extraction(chat: Chat, workdir: Path) -> dict[str, Any]:
    def extract(request: Any) -> Any:
        raw = _chat(chat, _extraction_prompt(request.text))
        payload = _json_block(raw)
        if isinstance(payload, dict):
            payload = payload.get("candidates")
        if not isinstance(payload, list):
            raise ValueError("model did not return a JSON list of candidates")
        return payload

    provider = CallableExtractionProvider(name="ollama", model=chat.model, extract=extract)
    rows: list[dict[str, Any]] = []
    with Engram(workdir / "extraction.db", extractor=provider) as engram:
        for index, (text, facts) in enumerate(EXTRACTION_CHUNKS):
            try:
                report = engram.ingest(
                    "eval",
                    text,
                    source_kind="document",
                    source_id=f"model-eval-{index}",
                    atomic=True,
                )
                contents = [
                    engram.get("eval", memory_id).content for memory_id in report.memory_ids
                ]
                joined = "\n".join(contents).casefold()
                found = [fact for fact in facts if fact.casefold() in joined]
                matching = [
                    content for content in contents if any(f in content.casefold() for f in facts)
                ]
                rows.append(
                    {
                        "chunk": index,
                        "facts": list(facts),
                        "stored": report.stored,
                        "duplicates": report.duplicates,
                        "rejected": report.rejected,
                        "rejections": [item.reason for item in report.rejections],
                        "chunk_errors": list(report.chunk_errors),
                        "contents": contents,
                        "facts_found": found,
                        "fact_recall": len(found) / len(facts) if facts else 0.0,
                        "memory_precision": len(matching) / len(contents) if contents else 0.0,
                    }
                )
            except (EngramError, RuntimeError, ValueError) as exc:
                rows.append(
                    {
                        "chunk": index,
                        "facts": list(facts),
                        "error": f"{type(exc).__name__}: {exc}",
                        "stored": 0,
                        "rejected": 0,
                        "chunk_errors": [str(exc)],
                        "contents": [],
                        "facts_found": [],
                        "fact_recall": 0.0,
                        "memory_precision": 0.0,
                    }
                )

    fact_recall = sum(row["fact_recall"] for row in rows) / len(rows) if rows else 0.0
    precision_rows = [row["memory_precision"] for row in rows if row["contents"]]
    return {
        "chunks": rows,
        "chunks_with_errors": sum(1 for row in rows if row.get("error") or row["chunk_errors"]),
        "mean_fact_recall": round(fact_recall, 4),
        "mean_memory_precision": (
            round(sum(precision_rows) / len(precision_rows), 4) if precision_rows else 0.0
        ),
        "stored": sum(row["stored"] for row in rows),
        "rejected": sum(row["rejected"] for row in rows),
    }


def _reasoning(chat: Chat, workdir: Path) -> dict[str, Any]:
    labelled = reasoning_eval._pair_index()
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    tp = fp = fn = tn = 0
    with Engram(workdir / "reasoning.db") as engram:
        ids = reasoning_eval._insert(engram, reasoning_eval._memories())
        memories = [engram.get("eval", ids[item.key].id) for item in reasoning_eval._memories()]
        for candidate in generate_candidates(memories, max_candidates=12):
            key = reasoning_eval._pair_key(candidate.left.id, candidate.right.id, ids)
            pair = labelled.get(key)
            request = ReasoningRequest(
                tenant_id="eval",
                left=candidate.left,
                right=candidate.right,
                candidate_reasons=candidate.reasons,
            )
            try:
                raw = _chat(chat, _reasoning_prompt(candidate))
                decision = validate_decision(request, _json_block(raw))
            except (RuntimeError, ValueError, ReasoningError) as exc:
                errors.append(f"{key}: {type(exc).__name__}: {exc}")
                rows.append({"pair": list(key), "error": str(exc)})
                continue
            predicted = (
                "conflict" if decision.verdict in ("contradicts", "supersedes") else "consistent"
            )
            expected = pair.label if pair else "unlabelled"
            if pair is not None:
                if expected == reasoning_eval.CONFLICT and predicted == "conflict":
                    tp += 1
                elif expected == reasoning_eval.CONSISTENT and predicted == "conflict":
                    fp += 1
                elif expected == reasoning_eval.CONFLICT:
                    fn += 1
                else:
                    tn += 1
            rows.append(
                {
                    "pair": list(key),
                    "expected": expected,
                    "predicted": predicted,
                    "verdict": decision.verdict,
                    "confidence": decision.confidence,
                    "rationale": decision.rationale,
                }
            )

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "pairs": rows,
        "errors": errors,
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def _context(chat: Chat, workdir: Path) -> dict[str, Any]:
    by_key = {query.key: query for query in context_eval._queries()}
    counter = CallableTokenCounter(
        lambda text: len(text.split()), name="estimate:whitespace", exact=False
    )
    rows: list[dict[str, Any]] = []
    with Engram(workdir / "context.db") as engram:
        ids = context_eval._seed(engram)
        for key, expected, forbidden in CONTEXT_CASES:
            query = by_key[key]
            package = context_eval._pipeline(
                engram, query.query, budget=context_eval.BUDGET, counter=counter, min_relevance=0.5
            )
            selected = [
                next(name for name, memory_id in ids.items() if memory_id == item.memory.id)
                for item in package.items
            ]
            try:
                answer = _chat(chat, _context_prompt(package.text, query.query)).strip()
                error = None
            except RuntimeError as exc:
                answer = ""
                error = f"{type(exc).__name__}: {exc}"
            folded = answer.casefold()
            rows.append(
                {
                    "query": key,
                    "expected": expected,
                    "forbidden": forbidden,
                    "answer": answer,
                    "correct": expected.casefold() in folded,
                    "forbidden_used": bool(forbidden and forbidden.casefold() in folded),
                    "selected": selected,
                    "gold_present": all(
                        ids[gold] in {item.memory.id for item in package.items}
                        for gold in query.gold
                    ),
                    "tokens": package.tokens_used,
                    "error": error,
                }
            )
    answered = [row for row in rows if row["error"] is None]
    return {
        "queries": rows,
        "answered": len(answered),
        "correct": sum(1 for row in answered if row["correct"]),
        "forbidden_used": sum(1 for row in answered if row["forbidden_used"]),
        "mean_tokens": round(sum(row["tokens"] for row in rows) / len(rows), 1) if rows else 0.0,
    }


def run(model: str, endpoint: str, timeout: float, max_output_tokens: int) -> dict[str, Any]:
    models = _models(endpoint, timeout)
    if model not in models:
        raise SystemExit(f"model {model!r} is not present in Ollama; run ollama list")
    usage = Usage()
    chat = Chat(
        endpoint=endpoint,
        model=model,
        timeout=timeout,
        max_output_tokens=max_output_tokens,
        usage=usage,
    )
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="engram-model-eval-") as directory:
        workdir = Path(directory)
        extraction = _extraction(chat, workdir)
        reasoning = _reasoning(chat, workdir)
        context = _context(chat, workdir)
    elapsed = time.perf_counter() - started
    info = models[model]
    return {
        "environment": {
            "engram": __version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "model": {
            "name": model,
            "digest": info.get("digest"),
            "size": info.get("size"),
            "endpoint": endpoint,
        },
        "config": {
            "temperature": 0,
            "seed": 0,
            "max_output_tokens": max_output_tokens,
            "timeout": timeout,
            "extraction_chunks": len(EXTRACTION_CHUNKS),
            "context_queries": len(CONTEXT_CASES),
        },
        "usage": {
            "calls": usage.calls,
            "prompt_tokens": usage.prompt_tokens,
            "eval_tokens": usage.eval_tokens,
            "seconds": round(usage.seconds, 3),
            "wall_seconds": round(elapsed, 3),
        },
        "extraction": extraction,
        "reasoning": reasoning,
        "context": context,
    }


def _print_report(report: dict[str, Any]) -> None:
    model = report["model"]
    usage = report["usage"]
    print(
        f"Engram {report['environment']['engram']} on {report['environment']['platform']}, "
        f"model {model['name']} ({str(model.get('digest') or 'digest unknown')[:12]})"
    )
    print(
        f"calls {usage['calls']}, prompt {usage['prompt_tokens']} tok, "
        f"generated {usage['eval_tokens']} tok, {usage['wall_seconds']} s"
    )
    extraction = report["extraction"]
    print(
        f"extraction: stored {extraction['stored']}, rejected {extraction['rejected']}, "
        f"mean fact recall {extraction['mean_fact_recall']:.1%}, "
        f"mean memory precision {extraction['mean_memory_precision']:.1%}, "
        f"chunks with errors {extraction['chunks_with_errors']}"
    )
    for row in extraction["chunks"]:
        if row.get("error"):
            print(f"  chunk {row['chunk']}: {row['error']}")
    reasoning = report["reasoning"]
    print(
        f"reasoning: precision {reasoning['precision']:.1%}, recall {reasoning['recall']:.1%}, "
        f"{reasoning['true_positives']} TP / {reasoning['false_positives']} FP / "
        f"{reasoning['false_negatives']} FN / {reasoning['true_negatives']} TN, "
        f"errors {len(reasoning['errors'])}"
    )
    context = report["context"]
    print(
        f"context: {context['correct']}/{context['answered']} correct, "
        f"forbidden used {context['forbidden_used']}, mean {context['mean_tokens']} tokens"
    )
    for row in context["queries"]:
        if row["error"]:
            print(f"  {row['query']}: {row['error']}")
        else:
            print(
                f"  {row['query']}: {row['answer'][:80]!r} "
                f"correct={row['correct']} forbidden={row['forbidden_used']} "
                f"selected={row['selected']}"
            )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="a model name already present in Ollama")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--max-output-tokens", type=int, default=512)
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="allow a non-loopback endpoint; memory text leaves this machine",
    )
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)

    parsed = urllib.parse.urlparse(args.endpoint)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        parser.error("--endpoint must be an absolute http or https URL")
    if not args.allow_remote and parsed.hostname not in LOCAL_HOSTS:
        parser.error("non-loopback endpoints need --allow-remote")
    if not 0.1 <= args.timeout <= 600.0:
        parser.error("--timeout must be between 0.1 and 600 seconds")
    if not 16 <= args.max_output_tokens <= 4_096:
        parser.error("--max-output-tokens must be between 16 and 4096")

    report = run(args.model, args.endpoint.rstrip("/"), args.timeout, args.max_output_tokens)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
