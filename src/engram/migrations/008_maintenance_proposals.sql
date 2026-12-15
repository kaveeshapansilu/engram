-- Maintenance items are proposals, not side effects. Keeping them in their own
-- table avoids overloading reasoning verdicts with retention actions. The shape
-- mirrors reasoning_proposals: idempotency key, base-state digests, status.
CREATE TABLE maintenance_proposals (
    tenant_id       TEXT NOT NULL,
    id              TEXT NOT NULL,
    action          TEXT NOT NULL,
    status          TEXT NOT NULL,
    memory_ids      TEXT NOT NULL,
    reason          TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    base_states     TEXT NOT NULL,
    detail          TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL,
    applied_at      TEXT,
    rejected_at     TEXT,
    PRIMARY KEY (tenant_id, id),
    UNIQUE (tenant_id, idempotency_key),
    CHECK (action IN ('expire', 'archive', 'forget', 'merge', 'summarize')),
    CHECK (status IN ('pending', 'applied', 'rejected', 'stale')),
    CHECK (length(memory_ids) > 2),
    CHECK (length(reason) > 0),
    CHECK (length(base_states) > 2)
);

CREATE INDEX maintenance_proposals_status
    ON maintenance_proposals (tenant_id, status, created_at);
