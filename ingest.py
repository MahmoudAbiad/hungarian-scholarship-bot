import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")

CORPUS_PATH = Path(os.environ.get("CORPUS_PATH", r"D:\المنحة الهنغارية dataset_clean\rag_corpus.jsonl"))
IMAGES_DIR = Path(os.environ.get("IMAGES_DIR", r"D:\المنحة الهنغارية dataset_clean\images_clean"))
PROGRESS_FILE = Path(os.environ.get("PROGRESS_FILE", r"D:\المنحة الهنغارية dataset_clean\ingested_ids.set"))
STORAGE_BUCKET = os.environ.get("SUPABASE_STORAGE_BUCKET", "scholarship-images")
UPLOAD_IMAGES_TO_STORAGE = os.environ.get("UPLOAD_IMAGES_TO_STORAGE", "true").lower() == "true"


def load_progress() -> set:
    if PROGRESS_FILE.exists():
        return set(PROGRESS_FILE.read_text(encoding="utf-8").splitlines())
    return set()


def save_progress(ingested_set: set):
    PROGRESS_FILE.write_text("\n".join(ingested_set), encoding="utf-8")


def ensure_bucket(sp_client):
    try:
        buckets = [b.name for b in sp_client.storage.list_buckets()]
        if STORAGE_BUCKET not in buckets:
            sp_client.storage.create_bucket(STORAGE_BUCKET, options={"public": True})
            print(f"Created public storage bucket: {STORAGE_BUCKET}")
    except Exception as e:
        print(f"Bucket check warning: {e}")


def upload_image_if_needed(sp_client, meta: dict) -> dict:
    if not UPLOAD_IMAGES_TO_STORAGE:
        return meta
    rel = meta.get("relative_path") or meta.get("filename")
    if not rel:
        return meta
    local_file = IMAGES_DIR / Path(rel).name
    if not local_file.exists():
        return meta
    try:
        storage_path = local_file.name
        with open(local_file, "rb") as f:
            sp_client.storage.from_(STORAGE_BUCKET).upload(
                path=storage_path,
                file=f,
                file_options={"content-type": "image/jpeg", "upsert": "true"},
            )
        public_url = sp_client.storage.from_(STORAGE_BUCKET).get_public_url(storage_path)
        meta = dict(meta)
        meta["image_url"] = public_url
    except Exception as e:
        print(f"Image upload warning ({local_file.name}): {e}")
    return meta


def main():
    if not SUPABASE_URL or not SUPABASE_KEY or not GEMINI_API_KEY:
        print("ERROR: Please set SUPABASE_URL, SUPABASE_KEY, and GEMINI_API_KEY in .env or environment.")
        return

    sp_client = create_client(SUPABASE_URL, SUPABASE_KEY)
    ai_client = genai.Client(api_key=GEMINI_API_KEY)

    if UPLOAD_IMAGES_TO_STORAGE:
        ensure_bucket(sp_client)

    ingested_ids = load_progress()
    print(f"Already ingested: {len(ingested_ids)}")

    records = []
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] not in ingested_ids:
                records.append(r)

    print(f"Remaining to ingest: {len(records)}")
    if not records:
        print("All records already ingested!")
        return

    BATCH_SIZE = 40
    for i in range(0, len(records), BATCH_SIZE):
        batch = records[i : i + BATCH_SIZE]
        texts = [b["text"][:2000] for b in batch]

        try:
            res = ai_client.models.embed_content(
                model="gemini-embedding-001",
                contents=texts,
                config=types.EmbedContentConfig(output_dimensionality=768),
            )
            embeddings = [e.values for e in res.embeddings]

            rows = []
            for b, emb in zip(batch, embeddings):
                meta = b.get("metadata", {}) or {}
                if b.get("source_type") == "image_screenshot":
                    meta = upload_image_if_needed(sp_client, meta)
                rows.append({
                    "id": b["id"],
                    "source_type": b["source_type"],
                    "content": b["text"],
                    "metadata": meta,
                    "embedding": emb,
                })

            sp_client.table("scholarship_vectors").upsert(rows).execute()
            for b in batch:
                ingested_ids.add(b["id"])
            save_progress(ingested_ids)
            print(f"[{i + len(batch)} / {len(records)}] Upserted {len(rows)} records.")
            time.sleep(0.4)
        except Exception as e:
            print(f"Batch {i} error: {e} — retrying in 5s...")
            time.sleep(5)


if __name__ == "__main__":
    main()
