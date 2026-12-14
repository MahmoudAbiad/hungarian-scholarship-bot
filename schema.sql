-- ========================================================
-- Supabase Hybrid FTS + Vector Setup for Hungarian Scholarship RAG Bot
-- ========================================================

-- 1. Enable pgvector extension (kept for optional future vector upgrades)
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Create main storage table
CREATE TABLE IF NOT EXISTS scholarship_vectors (
    id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(768)
);

-- 3. Create Full-Text Search index
CREATE INDEX IF NOT EXISTS scholarship_vectors_fts_idx
ON scholarship_vectors
USING gin (to_tsvector('simple', content));

-- 4. Fast Full-Text Search RPC with Recency and Authority Weighting
CREATE OR REPLACE FUNCTION search_documents_fts (
  search_query text,
  match_count int DEFAULT 6
)
RETURNS TABLE (
  id text,
  source_type text,
  content text,
  metadata jsonb,
  rank float
)
LANGUAGE sql STABLE
AS $$
  SELECT
    scholarship_vectors.id,
    scholarship_vectors.source_type,
    scholarship_vectors.content,
    scholarship_vectors.metadata,
    (
      ts_rank(to_tsvector('simple', scholarship_vectors.content), websearch_to_tsquery('simple', search_query))
      + CASE scholarship_vectors.source_type
          WHEN 'document' THEN 0.20          -- Official Guidelines/Calls have highest authority
          WHEN 'image_screenshot' THEN 0.10  -- Official screenshots/forms
          ELSE 0.0
        END
      + CASE
          WHEN coalesce(scholarship_vectors.metadata->>'date', '') >= '2025' THEN 0.15
          WHEN coalesce(scholarship_vectors.metadata->>'date', '') >= '2024' THEN 0.10
          WHEN coalesce(scholarship_vectors.metadata->>'date', '') >= '2023' THEN 0.05
          ELSE 0.0
        END
    )::float AS rank
  FROM scholarship_vectors
  WHERE to_tsvector('simple', scholarship_vectors.content) @@ websearch_to_tsquery('simple', search_query)
  ORDER BY rank DESC
  LIMIT match_count;
$$;

-- 5. Vector Similarity RPC with Recency and Official Authority Weighting
CREATE OR REPLACE FUNCTION match_documents (
  query_embedding vector(768),
  match_threshold float DEFAULT 0.35,
  match_count int DEFAULT 6
)
RETURNS TABLE (
  id text,
  source_type text,
  content text,
  metadata jsonb,
  similarity float
)
LANGUAGE sql STABLE
AS $$
  SELECT
    scholarship_vectors.id,
    scholarship_vectors.source_type,
    scholarship_vectors.content,
    scholarship_vectors.metadata,
    (
      (1 - (scholarship_vectors.embedding <=> query_embedding))
      + CASE scholarship_vectors.source_type
          WHEN 'document' THEN 0.15          -- Official Calls/Guides prioritized over casual chat
          WHEN 'image_screenshot' THEN 0.08
          ELSE 0.0
        END
      + CASE
          WHEN coalesce(scholarship_vectors.metadata->>'date', '') >= '2025' THEN 0.12
          WHEN coalesce(scholarship_vectors.metadata->>'date', '') >= '2024' THEN 0.08
          WHEN coalesce(scholarship_vectors.metadata->>'date', '') >= '2023' THEN 0.04
          ELSE 0.0
        END
    )::float AS similarity
  FROM scholarship_vectors
  WHERE scholarship_vectors.embedding IS NOT NULL
    AND (1 - (scholarship_vectors.embedding <=> query_embedding)) > match_threshold
  ORDER BY similarity DESC
  LIMIT match_count;
$$;

-- 6. Ensure permissions for Supabase API roles
GRANT ALL ON TABLE public.scholarship_vectors TO postgres, anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.search_documents_fts(text, integer) TO postgres, anon, authenticated, service_role;
GRANT EXECUTE ON FUNCTION public.match_documents(vector, double precision, integer) TO postgres, anon, authenticated, service_role;
