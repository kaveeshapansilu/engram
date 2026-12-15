# Deployment

This is for the optional HTTP service. The library needs none of it.

The short version: one process, one SQLite file on a local disk, a reverse proxy
that terminates TLS, an auth file only the service user can read, and backups
taken with `engram backup`. Everything below is detail.

## Before you expose it

- The service is not a multi-tenant SaaS control plane. A tenant is a trust
  boundary you assign. Do not map two untrusted users to the same tenant and call
  it isolation.
- The auth table is a static file read at startup. There is no self-service
  registration, password reset, token expiry or revocation endpoint. Put a real
  identity provider in front if you need those.
- SQLite is the only store. Do not put the database on NFS, SMB or another
  network filesystem unless you have tested locking under your workload.
- There is no built-in TLS listener. Terminate TLS in the proxy.

## Configuration

Required:

```bash
ENGRAM_DB=/data/engram.db
ENGRAM_AUTH_FILE=/run/engram/auth.json
```

Optional process limits:

| Variable | Default | Meaning |
| --- | --- | --- |
| `ENGRAM_MAX_BODY_BYTES` | 256000 | bytes actually received per request |
| `ENGRAM_MAX_CONCURRENT_REQUESTS` | 32 | in-flight requests before 503 |
| `ENGRAM_RATE_LIMIT_PER_MINUTE` | 600 | token bucket refill, 0 disables |
| `ENGRAM_RATE_LIMIT_BURST` | 60 | bucket capacity |

Invalid or out-of-range values stop startup with a message that names the
variable. They are not silently clamped.

The rate limiter and concurrency limiter are per process. Two workers mean two
buckets and two semaphores, so an external observer sees roughly twice the
configured rate. That is a real limitation, not a rounding error. If you need an
exact global limit, enforce it in the proxy or a shared store.

## Single process, multiple workers

Start with one process. SQLite allows one writer at a time, and the engine
serializes access inside a process anyway. More workers add memory and lock
contention before they add write throughput.

Multiple worker processes can read concurrently under WAL and will serialize
writes with `busy_timeout`. They also each own a connection, an in-memory rate
limiter and a concurrency semaphore. If you run more than one:

- keep the database on local disk
- set the proxy limit to `workers * ENGRAM_RATE_LIMIT_PER_MINUTE`
- expect 503s under write bursts rather than a growing queue
- test your shutdown path, because each worker closes its own connection

## Auth file and rotation

The file shape is in `examples/auth.example.json`:

```json
{
  "tokens": {
    "a-long-random-token": {
      "subject": "alice",
      "tenant_id": "user:alice",
      "scopes": ["read", "write", "maintain"]
    }
  }
}
```

Tokens must be at least 16 characters. The service compares them with
`hmac.compare_digest`, never logs them, and refuses to start if the file is
missing, unreadable or invalid. Create it with mode `0600` and mount it read-only
in a container.

The file is read once. Rotation means write a new file and restart the service.
A rolling restart leaves a window where old and new tokens are both accepted by
different processes. If that window is unacceptable, rotate behind a proxy or an
identity provider instead. There is no endpoint that writes this file.

## Reverse proxy and TLS

Terminate TLS at the proxy and forward to `127.0.0.1:8000`. The service does not
trust `X-Forwarded-*` headers, so do not use them for authorization. Set a body
limit at the proxy as well; the application limit protects the process, the proxy
limit protects the process from being the first thing that reads a large upload.

Caddy:

```caddyfile
memory.example.com {
    request_body {
        max_size 256KB
    }
    reverse_proxy 127.0.0.1:8000 {
        health_uri /readyz
        health_interval 10s
    }
}
```

nginx:

```nginx
server {
    listen 443 ssl;
    server_name memory.example.com;
    client_max_body_size 256k;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_set_header Host $host;
        proxy_read_timeout 30s;
    }
}
```

Do not add CORS for a browser origin. The service has no CORS middleware because
it is not designed to be called directly from a page. If you need that, put a
backend between the browser and Engram and decide the tenant there.

## Health and shutdown

- `GET /healthz` is liveness. It returns 200 and the version without touching
  storage. Use it to decide whether to restart a process.
- `GET /readyz` opens a trivial query. It returns 200 when the database answers,
  503 when it does not, and 503 once the lifespan is shutting down.
- Both are unauthenticated and contain no tenant data.

On `SIGTERM`, uvicorn stops accepting new connections and waits for in-flight
requests up to its graceful shutdown timeout. The lifespan closes the database
after the server stops. A load balancer can still send a request between its last
health check and the process leaving the pool, so give the proxy a short
`health_interval` and a drain delay. The service does not claim zero dropped
connections during shutdown.

The default Docker command has no explicit graceful timeout. If you have long
requests, set uvicorn's `--timeout-graceful-shutdown` to a value above your
slowest request and below your orchestrator's kill timeout.

## Backup

Use the online backup API, not `cp`:

```bash
engram --db /data/engram.db backup --to /backups/engram-2026-12-15.db
```

`engram backup` writes a consistent snapshot, including committed WAL content,
without stopping writers. The destination must not exist; a typo cannot clobber a
file. The command prints the path, or a JSON object with the byte count with
`--json`.

For a scheduled job, keep the last N snapshots and copy them off the host:

```bash
#!/bin/sh
set -eu
stamp=$(date -u +%Y%m%dT%H%M%SZ)
engram --db /data/engram.db backup --to "/backups/engram-$stamp.db"
find /backups -name 'engram-*.db' -mtime +14 -delete
```

The snapshot is a SQLite database. Check it before trusting it:

```bash
sqlite3 /backups/engram-2026-12-15.db 'PRAGMA integrity_check;'
```

A backup is not encrypted by Engram. Encrypt it at the filesystem or object store
layer if it leaves the host. It contains memory content and evidence quotes.

## Restore

Restore is a file swap while nothing has the database open:

1. Stop the service.
2. Keep the current database as a fallback.
3. Run `PRAGMA integrity_check` on the snapshot.
4. Copy the snapshot to `ENGRAM_DB`.
5. Start the service and check `/readyz`.
6. Spot-check a known memory through the API.

```bash
systemctl stop engram
sqlite3 /backups/engram-2026-12-15.db 'PRAGMA integrity_check;'
mv /data/engram.db /data/engram.db.before-restore
cp /backups/engram-2026-12-15.db /data/engram.db
chown engram:engram /data/engram.db
systemctl start engram
```

If the old database still has `-wal` and `-shm` files, do not copy those next to
the restored file. Remove or move them with the old database. A stale WAL from a
different database is not a recovery aid.

## Migrations

Migrations are append-only SQL files applied when the database is opened. Each
migration and its bookkeeping row commit together. Opening an older database
applies the missing migrations; opening a database with a newer schema than the
binary knows about fails instead of guessing.

There is no down migration. To roll back a release, restore the snapshot taken
before the upgrade. Test the upgrade on a copy of the backup first:

```bash
cp /backups/engram-2026-12-15.db /tmp/upgrade-test.db
ENGRAM_DB=/tmp/upgrade-test.db engram --db /tmp/upgrade-test.db stats
```

Run the check with the new binary and the same environment the service uses. If
the migration fails, the database is left at the previous version and the
service does not start.

## Container

```bash
docker build -t engram .
docker run --rm -p 8000:8000 \
  -v "$PWD/data:/data" \
  -v "$PWD/auth.json:/run/engram/auth.json:ro" \
  -e ENGRAM_AUTH_FILE=/run/engram/auth.json \
  engram
```

The image runs as uid 10001 and stores the database under `/data`. Mount that
volume on local disk. The container has no default token and fails closed without
an auth file. Pin the image by digest if you publish it; this repository does not
publish images.

## What is not here

No metrics endpoint, no tracing exporter, no hosted control plane, no automatic
token rotation, no distributed rate limiting and no TLS listener. Those are
deliberate omissions, not configuration you forgot to enable. Add them at the
edge or in the application, and keep the core free of hidden network calls.
