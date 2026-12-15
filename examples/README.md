# Examples

Every example runs offline. None of them needs a model provider or an API key.

| File | What it shows |
| --- | --- |
| `quickstart.py` | Store, recall and pack context with only the base install |
| `http_client.py` | Talk to the FastAPI service with the standard library |
| `mcp_config.json` | Point an MCP client at `engram-mcp` for one tenant |
| `auth.example.json` | Shape of the bearer token file the server reads |

## Quickstart

```bash
uv run python examples/quickstart.py
```

Pass `--db path.db` to keep the database instead of using a temp file.

## HTTP service

Copy `auth.example.json`, replace the token with something random, and start the
server with the `server` extra:

```bash
uv sync --extra server
cp examples/auth.example.json auth.json
ENGRAM_DB=./engram.db ENGRAM_AUTH_FILE=./auth.json \
  uv run uvicorn --factory engram.api:create_app_from_env --port 8000
```

Then in another shell:

```bash
ENGRAM_TOKEN='replace-this-with-a-long-random-token' \
  uv run python examples/http_client.py --memory "Billing deploys on Fridays"
```

The service resolves the tenant from the token. Sending a different
`X-Engram-Tenant` header returns 403, and the request body cannot set a tenant at
all.

## MCP

Install the extra, then register the server with your client using
`mcp_config.json` as a template:

```bash
uv sync --extra mcp
engram-mcp --db ./engram.db --tenant user:alice --read-only
```

Drop `--read-only` to expose `remember_memory`. `forget_memory` stays hidden
unless you also pass `--allow-forget`, and even then it requires
`confirm="DELETE"`.

## Docker

```bash
docker build -t engram .
docker run --rm -p 8000:8000 \
  -v "$PWD/data:/data" \
  -v "$PWD/auth.json:/run/engram/auth.json:ro" \
  -e ENGRAM_DB=/data/engram.db \
  -e ENGRAM_AUTH_FILE=/run/engram/auth.json \
  engram
```

The image contains the HTTP service only. It has no default token, so it refuses
to start without an auth file.
