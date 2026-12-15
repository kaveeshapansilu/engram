-- Valid time is separate from recording time. Existing rows already carry an
-- occurrence timestamp, so use it as the validity start. A null valid_to means
-- "no known end", which is not the same as "valid until now".
ALTER TABLE memories ADD COLUMN valid_from TEXT;
ALTER TABLE memories ADD COLUMN valid_to TEXT;
ALTER TABLE memories ADD COLUMN superseded_by TEXT;

UPDATE memories SET valid_from = occurred_at WHERE valid_from IS NULL;

CREATE INDEX memories_tenant_validity ON memories (tenant_id, valid_from, valid_to);
CREATE INDEX memories_superseded_by ON memories (tenant_id, superseded_by);

ALTER TABLE memory_versions ADD COLUMN valid_from TEXT;
ALTER TABLE memory_versions ADD COLUMN valid_to TEXT;
ALTER TABLE memory_versions ADD COLUMN superseded_by TEXT;

UPDATE memory_versions SET valid_from = occurred_at WHERE valid_from IS NULL;

-- SQLite cannot alter a CHECK constraint. Rebuild the link table so supersession
-- and support edges can be stored next to the existing dependency and
-- contradiction edges. The composite foreign keys are repeated on purpose.
CREATE TABLE memory_links_new (
    tenant_id  TEXT NOT NULL,
    from_id    TEXT NOT NULL,
    to_id      TEXT NOT NULL,
    relation   TEXT NOT NULL,
    created_by TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, from_id, to_id, relation),
    CHECK (relation IN ('depends_on', 'contradicts', 'supersedes', 'supports')),
    CHECK (from_id <> to_id),
    FOREIGN KEY (tenant_id, from_id) REFERENCES memories (tenant_id, id) ON DELETE CASCADE,
    FOREIGN KEY (tenant_id, to_id) REFERENCES memories (tenant_id, id) ON DELETE CASCADE
);

INSERT INTO memory_links_new (tenant_id, from_id, to_id, relation, created_by, created_at)
SELECT tenant_id, from_id, to_id, relation, created_by, created_at
FROM memory_links;

DROP TABLE memory_links;
ALTER TABLE memory_links_new RENAME TO memory_links;

CREATE INDEX memory_links_target ON memory_links (tenant_id, to_id, relation);
CREATE INDEX memory_links_source_relation ON memory_links (tenant_id, from_id, relation);
