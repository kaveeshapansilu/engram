# Release checklist

Alpha release candidate: `0.3.0a2`. Nothing here publishes a package, image or
GitHub release. The maintainer owns those steps.

## Verdict

Not ready to publish. The code and artifacts are in good shape for an alpha
candidate, but the real-model evidence is one small local run and no external
security review has been completed. See "Blockers" below. Do not tag this as a
finished release.

## Blockers

1. **Publishing is a manual step.** The distribution is `engram-local`, and a
   pending PyPI trusted publisher has been accepted for it. The project is still
   unpublished. The import package, CLI, MCP entry point and environment
   variables are unchanged. Public PyPI stays off until explicitly authorized.
2. **Real-model evaluation is thin.** A bounded local run exists: extraction,
   reasoning and context were measured against `mistral:latest` through Ollama.
   That is one small model on a small fixture. No hosted model, no embedding
   model from a paid API and no long-horizon benchmark was run. Treat the numbers
   as a smoke test, not a quality claim.
3. **No external security review.** The threat model and tests are documented,
   but nobody outside the project has reviewed the HTTP, MCP or SQLite paths.

## Alpha notes

- The public API may change between alpha minors. The invariants in
  `ARCHITECTURE.md` are the stable part.
- The HTTP service is single-process by default. The rate limiter and concurrency
  limiter are process-local.
- The base install stays offline. The semantic extra downloads a model only when
  the caller passes `allow_download=True`.
- Backups are SQLite snapshots, not encrypted by Engram. Protect them like the
  live database.
- Bug reports against an unpublished checkout are still useful; include the
  commit id and the exact command.

## Publishing

The release workflow is manual and runs against an existing annotated tag:

```bash
gh workflow run release.yml -f version=0.3.0a2
```

It builds the wheel, sdist and `SHA256SUMS`, pushes
`ghcr.io/kaveeshapansilu/engram:<version>` as a private package, and creates or
updates the GitHub pre-release. PyPI publishing is off by default.

Before passing `-f publish_pypi=true`, add a pending trusted publisher on PyPI
for project `engram-local`, owner `kaveeshapansilu`, repository `engram`, workflow
`release.yml` and environment `pypi`. The publish job uses OIDC; no API token is
stored in the repository.

## Checks

Run these before tagging a candidate. Record the commit id and the output.

```bash
uv sync --all-extras
uv lock --check
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
uv run python benchmarks/suite.py --quick
uv run python benchmarks/context_eval.py
uv run python benchmarks/retrieval_eval.py --providers lexical,hashing
uv run python benchmarks/reasoning_eval.py
uv run python benchmarks/graph_bench.py --sizes 100,500
uv run python benchmarks/model_eval.py --model mistral:latest   # opt-in, needs Ollama
```

- [ ] Working tree is clean and the commit is pushed to `origin/main`
- [ ] Four required checks pass (ruff, format, mypy, pytest)
- [ ] Evaluation suite reports zero failed capability checks
- [ ] Benchmark output is recorded, not committed
- [ ] `uv build` produces a wheel and an sdist
- [ ] `twine check dist/*` passes
- [ ] Wheel installs in a clean venv with only base dependencies
- [ ] Base import does not pull FastAPI, MCP, numpy or a model runtime
- [ ] Wheel installs with `[server,mcp]` and both adapters import
- [ ] Sdist builds and installs in a clean venv
- [ ] CLI `engram --help` works from the installed wheel
- [ ] Docker image builds and refuses to start without `ENGRAM_AUTH_FILE`
- [ ] Docker image answers `/healthz`; unauthenticated requests get 401
- [ ] Backup and restore were exercised on a copy of a database
- [ ] No credentials, tokens, private keys, database files or generated output
      are tracked
- [ ] `pip-audit` has no known vulnerabilities in installed dependencies
- [ ] License and third-party review is current (`THIRD_PARTY.md`)
- [ ] README quickstarts still run
- [ ] Distribution name is available or owned by the maintainer (`engram-local`
      has an accepted pending trusted publisher, not a published project)
- [ ] Version in `src/engram/__init__.py` matches the tag
- [ ] `CHANGELOG.md` has the release date and known limitations

## Commands used for this candidate

```bash
# artifacts
uv build
uvx twine check dist/*

# base install
uv venv /tmp/engram-base
uv pip install --python /tmp/engram-base/bin/python dist/*.whl
/tmp/engram-base/bin/python -c "import engram; print(engram.__version__)"
/tmp/engram-base/bin/engram --help

# extras
uv venv /tmp/engram-extras
WHEEL=$(ls dist/*.whl)
uv pip install --python /tmp/engram-extras/bin/python "${WHEEL}[server,mcp]"
/tmp/engram-extras/bin/python -c "import engram.api, engram.mcp_server"

# secret scan
git grep -nE "sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|BEGIN (RSA|OPENSSH|EC) PRIVATE KEY"
git ls-files | grep -E "\.(db|sqlite|pem|key|p12)$"
```

## Publishing, which this document does not do

If the blockers are cleared, the maintainer can build once, verify the artifacts,
publish with a token scoped to the project, and create a GitHub release from the
same commit. Do not rebuild between checks and publish. Do not upload the Docker
image until its registry and digest are decided. This repository has no publish
workflow and no repository secrets.
