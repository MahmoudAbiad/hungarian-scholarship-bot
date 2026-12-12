import json
import os
import re
import time
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")

# Support single key or comma-separated keys for faster rotation
_keys_raw = os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY", "")
GEMINI_API_KEYS = [k.strip() for k in _keys_raw.split(",") if k.strip()]

CORPUS_PATH = Path(os.environ.get("CORPUS_PATH", r"D:\المنحة الهنغارية dataset_clean\rag_corpus.jsonl"))
IMAGES_DIR = Path(os.environ.get("IMAGES_DIR", r"D:\المنحة الهنغارية dataset_clean\images_clean"))
PROGRESS_FILE = Path(os.environ.get("PROGRESS_FILE", r"D:\المنحة الهنغارية dataset_clean\ingested_ids.set"))
STORAGE_BUCKET = os.environ.get("SUPABASE_STORAGE_BUCKET", "scholarship-images")
UPLOAD_IMAGES_TO_STORAGE = os.environ.get("UPLOAD_IMAGES_TO_STORAGE", "true").lower() == "true"

EMBEDDING_MODEL = "gemini-embedding-001"
RETRY_DELAY_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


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


def priority_key(rec: dict):
    # Prioritize documents and screenshots first, then longest Q&A threads, then posts
    order = {"document": 0, "image_screenshot": 1, "telegram_thread": 2, "telegram_post": 3}
    return (order.get(rec.get("source_type"), 4), -rec.get("char_count", 0))


def main():
    if not SUPABASE_URL or not SUPABASE_KEY or not GEMINI_API_KEYS:
        print("ERROR: Please set SUPABASE_URL, SUPABASE_KEY, and GEMINI_API_KEY in .env")
        return

    sp_client = create_client(SUPABASE_URL, SUPABASE_KEY)
    ai_clients = [genai.Client(api_key=k) for k in GEMINI_API_KEYS]
    key_idx = 0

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

    records.sort(key=priority_key)
    print(f"Remaining to ingest: {len(records)} (sorted by priority: docs -> screenshots -> threads -> posts)")
    if not records:
        print("All records already ingested!")
        return

    # Free tier allows 100 embed items/minute per key -> batch of 45 every ~28s stays safely under limit
    BATCH_SIZE = 45
    i = 0
    while i < len(records):
        batch = records[i : i + BATCH_SIZE]
        texts = [b["text"][:2000] for b in batch]
        client = ai_clients[key_idx % len(ai_clients)]

        try:
            res = client.models.embed_content(
                model=EMBEDDING_MODEL,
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

            i += len(batch)
            print(f"[{i} / {len(records)}] Upserted {len(rows)} records.")
            # Pace requests evenly when using 1 key (~95 items/min)
            if len(ai_clients) == 1:
                time.sleep(28)
            else:
                key_idx += 1
                time.sleep(1)

        except Exception as e:
            err_str = str(e)
            if len(ai_clients) > 1:
                key_idx += 1
                print(f"Key rotated due to error on batch {i}: {err_str[:120]}")
                time.sleep(2)
                continue

            m = RETRY_DELAY_RE.search(err_str)
            wait_sec = int(float(m.group(1))) + 3 if m else 30
            print(f"Rate limit/error on batch {i}. Waiting {wait_sec}s and retrying SAME batch...")
            time.sleep(wait_sec)


if __name__ == "__main__":
    main()
