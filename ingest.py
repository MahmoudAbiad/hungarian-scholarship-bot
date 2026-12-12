import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")

CORPUS_PATH = Path(os.environ.get("CORPUS_PATH", r"D:\المنحة الهنغارية dataset_clean\rag_corpus.jsonl"))
IMAGES_DIR = Path(os.environ.get("IMAGES_DIR", r"D:\المنحة الهنغارية dataset_clean\images_clean"))
PROGRESS_FILE = Path(os.environ.get("PROGRESS_FILE", r"D:\المنحة الهنغارية dataset_clean\ingested_fts_ids.set"))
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


def upload_one_image(sp_client, rec: dict) -> dict:
    meta = dict(rec.get("metadata", {}) or {})
    if not UPLOAD_IMAGES_TO_STORAGE or rec.get("source_type") != "image_screenshot":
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
        meta["image_url"] = sp_client.storage.from_(STORAGE_BUCKET).get_public_url(storage_path)
    except Exception as e:
        print(f"Image upload warning ({local_file.name}): {e}")
    return meta


def main():
    if not SUPABASE_URL or not SUPABASE_KEY:
        print("ERROR: Please set SUPABASE_URL and SUPABASE_KEY in .env")
        return

    sp_client = create_client(SUPABASE_URL, SUPABASE_KEY)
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

    print(f"Remaining to ingest (Fast FTS mode — zero AI rate limits): {len(records)}")
    if not records:
        print("All records already ingested!")
        return

    BATCH_SIZE = 150
    with ThreadPoolExecutor(max_workers=10) as pool:
        for i in range(0, len(records), BATCH_SIZE):
            batch = records[i : i + BATCH_SIZE]

            # Upload any screenshot images in parallel
            metas = list(pool.map(lambda r: upload_one_image(sp_client, r), batch))

            rows = []
            for b, meta in zip(batch, metas):
                # Strip null bytes if any from PDF extraction
                clean_content = b["text"].replace("\x00", "")
                rows.append({
                    "id": b["id"],
                    "source_type": b["source_type"],
                    "content": clean_content,
                    "metadata": meta,
                })

            sp_client.table("scholarship_vectors").upsert(rows).execute()
            for b in batch:
                ingested_ids.add(b["id"])
            save_progress(ingested_ids)

            print(f"[{min(i + len(batch), len(records))} / {len(records)}] Upserted {len(rows)} records.")

    print("Done! All records and images are live in Supabase.")


if __name__ == "__main__":
    main()
