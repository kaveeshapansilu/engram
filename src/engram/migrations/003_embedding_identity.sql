ALTER TABLE memory_embeddings ADD COLUMN provider TEXT NOT NULL DEFAULT '';
ALTER TABLE memory_embeddings ADD COLUMN revision TEXT NOT NULL DEFAULT '1';

-- Rows written before provider/revision existed used the model name as their
-- identity. Keep the bundled hashing vectors valid across the upgrade instead of
-- forcing a full re-index.
UPDATE memory_embeddings
SET provider = 'engram-hash',
    revision = 'v' || substr(model, 14, 1)
WHERE model LIKE 'engram-hash-v_-%';

UPDATE memory_embeddings SET provider = model WHERE provider = '';

CREATE INDEX memory_embeddings_identity
    ON memory_embeddings (tenant_id, model, dimensions, provider, revision);
