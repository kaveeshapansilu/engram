CREATE TABLE reasoning_proposals (
    tenant_id          TEXT    NOT NULL,
    id                 TEXT    NOT NULL,
    left_id            TEXT    NOT NULL,
    right_id           TEXT    NOT NULL,
    verdict            TEXT    NOT NULL,
    winner_id          TEXT,
    loser_id           TEXT,
    confidence         REAL    NOT NULL,
    rationale          TEXT    NOT NULL,
    provider           TEXT    NOT NULL,
    model              TEXT    NOT NULL,
    status             TEXT    NOT NULL,
    base_version_left  INTEGER NOT NULL,
    base_version_right INTEGER NOT NULL,
    idempotency_key    TEXT    NOT NULL,
    actor              TEXT    NOT NULL,
    detail             TEXT    NOT NULL DEFAULT '{}',
    created_at         TEXT    NOT NULL,
    updated_at         TEXT    NOT NULL,
    applied_at         TEXT,
    rejected_at        TEXT,
    PRIMARY KEY (tenant_id, id),
    UNIQUE (tenant_id, idempotency_key),
    CHECK (verdict IN ('contradicts', 'supersedes', 'consistent', 'insufficient_evidence')),
    CHECK (status IN ('pending', 'applied', 'rejected', 'stale')),
    CHECK (left_id <> right_id),
    CHECK (confidence >= 0.0 AND confidence <= 1.0),
    CHECK (base_version_left >= 1 AND base_version_right >= 1),
    CHECK (length(rationale) > 0),
    FOREIGN KEY (tenant_id, left_id) REFERENCES memories (tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, right_id) REFERENCES memories (tenant_id, id) ON DELETE CASCADE
);

CREATE INDEX reasoning_proposals_status
    ON reasoning_proposals (tenant_id, status, created_at);

CREATE INDEX reasoning_proposals_pair
    ON reasoning_proposals (tenant_id, left_id, right_id);
