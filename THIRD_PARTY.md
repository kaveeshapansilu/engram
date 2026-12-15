# Third-party dependencies

Engram is Apache-2.0. It does not vendor dependency source, so their licenses
apply to the installed distributions, not to this repository's files. This list
covers direct dependencies. Transitive dependencies come with their own licenses;
review the lockfile and your installed environment before distributing a bundle.

## Runtime

| Package | Constraint | License | Why |
| --- | --- | --- | --- |
| `pydantic` | `>=2.10,<3` | MIT | Boundary models and validation |

## Optional extras

| Package | Extra | License | Why |
| --- | --- | --- | --- |
| `fastapi` | `server` | MIT | HTTP routing and request models |
| `uvicorn` | `server` | BSD-3-Clause | ASGI server |
| `mcp` | `mcp` | MIT | MCP server SDK 2.x |
| `sentence-transformers` | `semantic` | Apache-2.0 | Local embedding model wrapper |
| `numpy` | `fast` | BSD-3-Clause, 0BSD, MIT, Zlib, CC0-1.0 | Batch vector scoring |

The `semantic` extra pulls PyTorch, Transformers, Hugging Face Hub and their
transitive dependencies. Those are large and have their own terms. Engram does
not download weights unless `allow_download=True` is passed explicitly.

## Development only

Not shipped to users:

| Package | License |
| --- | --- |
| `pytest` | MIT |
| `hypothesis` | MPL-2.0 |
| `httpx` | BSD-3-Clause |
| `mypy` | MIT |
| `ruff` | MIT |

## Attribution

The repository keeps the Apache-2.0 [`LICENSE`](LICENSE). Dependency license
texts are not copied into the repository because no dependency code is
redistributed here. If you build a container, a bundled binary or another artifact
that includes dependencies, include the notices those licenses require. The
provided Dockerfile installs packages with pip and does not flatten them into the
Engram source tree.

No dependency is used to phone home. `pydantic` and the base engine make no
network calls. The optional model and MCP paths can use the network only when the
caller configures them to.

Last reviewed: 2026-12-15, against the versions in `uv.lock`.
