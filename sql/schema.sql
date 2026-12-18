-- Source of truth for enrolled faces. Embeddings are AES-256-GCM encrypted by the application;
-- the database never sees a plaintext vector. Requires PostgreSQL 13+ (gen_random_uuid built in).

CREATE TABLE IF NOT EXISTS face_encodings (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id       TEXT NOT NULL UNIQUE,
    embedding_enc   BYTEA NOT NULL,                 -- AES-256-GCM ciphertext of float32[512] + 16-byte tag
    nonce           BYTEA NOT NULL CHECK (octet_length(nonce) = 12),
    key_version     SMALLINT NOT NULL DEFAULT 1,    -- which master key encrypted this row (rotation)
    quality_score   REAL,                           -- MagFace norm ||e||_2 at enrollment
    model_version   TEXT NOT NULL,                  -- e.g. 'magface-iresnet50-v1'
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS face_encodings_key_version_idx ON face_encodings (key_version);

-- Least-privilege role for the API service (run once as an admin; set the password out of band):
--   CREATE ROLE facerec_api LOGIN PASSWORD '...';
--   GRANT SELECT, INSERT, UPDATE, DELETE ON face_encodings TO facerec_api;
