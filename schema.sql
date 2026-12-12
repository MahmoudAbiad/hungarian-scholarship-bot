-- ========================================================
-- Supabase Vector Setup for Hungarian Scholarship RAG Bot
-- ========================================================

-- 1. Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Create vector storage table
CREATE TABLE IF NOT EXISTS scholarship_vectors (
    id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    embedding vector(768)
);

-- 3. Create HNSW index for fast cosine similarity search
CREATE INDEX IF NOT EXISTS scholarship_vectors_embedding_hnsw_idx
ON scholarship_vectors
USING hnsw (embedding vector_cosine_ops);

-- 4. Create Full-Text Search index for hybrid matching
CREATE INDEX IF NOT EXISTS scholarship_vectors_fts_idx
ON scholarship_vectors
USING gin (to_tsvector('simple', content));

-- 5. Similarity search RPC function
CREATE OR REPLACE FUNCTION match_documents (
  query_embedding vector(768),
  match_threshold float DEFAULT 0.22,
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
    1 - (scholarship_vectors.embedding <=> query_embedding) AS similarity
  FROM scholarship_vectors
  WHERE 1 - (scholarship_vectors.embedding <=> query_embedding) > match_threshold
  ORDER BY scholarship_vectors.embedding <=> query_embedding
  LIMIT match_count;
$$;
