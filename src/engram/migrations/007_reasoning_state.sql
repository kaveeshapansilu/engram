-- A version number is not enough to decide whether a proposal is stale.
-- Evidence can be attached and dependency links added without touching the
-- memory row, and both change what the proposal was reasoning about. Store a
-- digest of the state each side had when the proposal was generated.
ALTER TABLE reasoning_proposals ADD COLUMN base_state_left TEXT;
ALTER TABLE reasoning_proposals ADD COLUMN base_state_right TEXT;
