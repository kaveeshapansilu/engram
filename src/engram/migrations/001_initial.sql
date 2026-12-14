CREATE TABLE memories (
    tenant_id          TEXT    NOT NULL,
    id                 TEXT    NOT NULL,
    kind               TEXT    NOT NULL,
    content            TEXT    NOT NULL,
    content_sha256     TEXT    NOT NULL,
    tags               TEXT    NOT NULL DEFAULT '[]',
    tags_text          TEXT    NOT NULL DEFAULT '',
    metadata           TEXT    NOT NULL DEFAULT '{}',
    status             TEXT    NOT NULL DEFAULT 'active',
    importance         REAL    NOT NULL DEFAULT 0.5,
    confidence         REAL    NOT NULL DEFAULT 1.0,
    version            INTEGER NOT NULL DEFAULT 1,
    occurred_at        TEXT    NOT NULL,
    created_at         TEXT    NOT NULL,
    updated_at         TEXT    NOT NULL,
    expires_at         TEXT,
    invalidated_at     TEXT,
    invalidation_reason TEXT,
    last_accessed_at   TEXT,
    access_count       INTEGER NOT NULL DEFAULT 0,
    idempotency_key    TEXT,
    PRIMARY KEY (tenant_id, id),
    UNIQUE (tenant_id, idempotency_key),
    CHECK (kind IN ('episodic', 'semantic', 'procedural', 'working')),
    CHECK (status IN ('active', 'invalidated', 'superseded')),
    CHECK (importance >= 0.0 AND importance <= 1.0),
    CHECK (confidence >= 0.0 AND confidence <= 1.0),
    CHECK (version >= 1),
    CHECK (access_count >= 0),
    CHECK (length(content) > 0)
);

CREATE INDEX memories_tenant_status ON memories (tenant_id, status);
CREATE INDEX memories_tenant_kind ON memories (tenant_id, kind);
CREATE INDEX memories_tenant_occurred ON memories (tenant_id, occurred_at);

CREATE TABLE evidence (
    tenant_id     TEXT NOT NULL,
    id            TEXT NOT NULL,
    memory_id     TEXT NOT NULL,
    kind          TEXT NOT NULL,
    source_id     TEXT NOT NULL,
    quote         TEXT NOT NULL,
    quote_sha256  TEXT NOT NULL,
    observed_at   TEXT NOT NULL,
    metadata      TEXT NOT NULL DEFAULT '{}',
    created_at    TEXT NOT NULL,
    PRIMARY KEY (tenant_id, id),
    UNIQUE (tenant_id, memory_id, source_id, quote_sha256),
    CHECK (kind IN ('conversation', 'document', 'tool', 'web', 'observation', 'import', 'manual')),
    CHECK (length(quote) > 0),
    FOREIGN KEY (tenant_id, memory_id) REFERENCES memories (tenant_id, id) ON DELETE CASCADE
);

CREATE INDEX evidence_memory ON evidence (tenant_id, memory_id, observed_at);

CREATE TABLE memory_versions (
    tenant_id     TEXT    NOT NULL,
    memory_id     TEXT    NOT NULL,
    version       INTEGER NOT NULL,
    kind          TEXT    NOT NULL,
    content       TEXT    NOT NULL,
    tags          TEXT    NOT NULL,
    metadata      TEXT    NOT NULL,
    status        TEXT    NOT NULL,
    importance    REAL    NOT NULL,
    confidence    REAL    NOT NULL,
    occurred_at   TEXT    NOT NULL,
    expires_at    TEXT,
    actor         TEXT    NOT NULL,
    reason        TEXT    NOT NULL,
    created_at    TEXT    NOT NULL,
    PRIMARY KEY (tenant_id, memory_id, version),
    FOREIGN KEY (tenant_id, memory_id) REFERENCES memories (tenant_id, id) ON DELETE CASCADE
);

CREATE TABLE memory_links (
    tenant_id  TEXT NOT NULL,
    from_id    TEXT NOT NULL,
    to_id      TEXT NOT NULL,
    relation   TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, from_id, to_id, relation),
    CHECK (relation IN ('depends_on', 'contradicts')),
    CHECK (from_id <> to_id),
    FOREIGN KEY (tenant_id, from_id) REFERENCES memories (tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, to_id) REFERENCES memories (tenant_id, id) ON DELETE CASCADE
);

CREATE INDEX memory_links_target ON memory_links (tenant_id, to_id, relation);

CREATE TABLE audit_events (
    id         TEXT PRIMARY KEY,
    tenant_id  TEXT NOT NULL,
    action     TEXT NOT NULL,
    memory_id  TEXT,
    actor      TEXT NOT NULL,
    detail     TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE INDEX audit_tenant_time ON audit_events (tenant_id, created_at);

CREATE VIRTUAL TABLE memory_fts USING fts5(
    content,
    tags,
    content='memories',
    content_rowid='rowid',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER memories_after_insert AFTER INSERT ON memories BEGIN
    INSERT INTO memory_fts (rowid, content, tags)
    VALUES (new.rowid, new.content, new.tags_text);
END;

CREATE TRIGGER memories_after_delete AFTER DELETE ON memories BEGIN
    INSERT INTO memory_fts (memory_fts, rowid, content, tags)
    VALUES ('delete', old.rowid, old.content, old.tags_text);
END;

CREATE TRIGGER memories_after_update AFTER UPDATE OF content, tags_text ON memories BEGIN
    INSERT INTO memory_fts (memory_fts, rowid, content, tags)
    VALUES ('delete', old.rowid, old.content, old.tags_text);
    INSERT INTO memory_fts (rowid, content, tags)
    VALUES (new.rowid, new.content, new.tags_text);
END;
