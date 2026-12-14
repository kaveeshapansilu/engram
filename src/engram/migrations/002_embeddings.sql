CREATE TABLE memory_embeddings (
    tenant_id      TEXT    NOT NULL,
    memory_id      TEXT    NOT NULL,
    model          TEXT    NOT NULL,
    dimensions     INTEGER NOT NULL,
    vector         BLOB    NOT NULL,
    content_sha256 TEXT    NOT NULL,
    created_at     TEXT    NOT NULL,
    updated_at     TEXT    NOT NULL,
    PRIMARY KEY (tenant_id, memory_id, model),
    CHECK (dimensions > 0),
    CHECK (length(vector) = dimensions * 4),
    FOREIGN KEY (tenant_id, memory_id) REFERENCES memories (tenant_id, id) ON DELETE CASCADE
);

CREATE INDEX memory_embeddings_scan ON memory_embeddings (tenant_id, model, dimensions);
