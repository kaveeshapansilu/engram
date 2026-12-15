ALTER TABLE evidence ADD COLUMN trust TEXT NOT NULL DEFAULT 'unknown'
    CHECK (trust IN ('user', 'tool', 'web', 'document', 'unknown'));

-- Existing rows predate trust levels. Derive the closest honest value from the
-- evidence kind instead of calling everything a user statement.
UPDATE evidence
SET trust = CASE kind
    WHEN 'conversation' THEN 'user'
    WHEN 'tool' THEN 'tool'
    WHEN 'observation' THEN 'tool'
    WHEN 'web' THEN 'web'
    WHEN 'document' THEN 'document'
    WHEN 'import' THEN 'document'
    ELSE 'unknown'
END;

CREATE INDEX evidence_trust ON evidence (tenant_id, trust, observed_at);
