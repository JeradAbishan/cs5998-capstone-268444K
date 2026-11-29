CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS legal_sections (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id text NOT NULL,
    title text NOT NULL,
    section text NOT NULL,
    embedding vector(384) NOT NULL
);
CREATE INDEX IF NOT EXISTS legal_sections_source ON legal_sections (source_id);

CREATE TABLE IF NOT EXISTS legal_passages (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    section_id bigint NOT NULL REFERENCES legal_sections ON DELETE CASCADE,
    ordinal integer NOT NULL,
    body text NOT NULL,
    length integer NOT NULL,
    embedding vector(384) NOT NULL,
    UNIQUE (section_id, ordinal)
);
CREATE TABLE IF NOT EXISTS legal_terms (
    passage_id bigint NOT NULL REFERENCES legal_passages ON DELETE CASCADE,
    term text NOT NULL,
    frequency integer NOT NULL,
    PRIMARY KEY (passage_id, term)
);
CREATE INDEX IF NOT EXISTS legal_terms_lookup ON legal_terms (term);
