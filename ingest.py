import json
import os
import threading
import time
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
IMAGES_DONE_FILE = Path(os.environ.get("IMAGES_DONE_FILE", r"D:\المنحة الهنغارية dataset_clean\uploaded_images.set"))
STORAGE_BUCKET = os.environ.get("SUPABASE_STORAGE_BUCKET", "scholarship-images")
UPLOAD_IMAGES_TO_STORAGE = os.environ.get("UPLOAD_IMAGES_TO_STORAGE", "true").lower() == "true"

_thread_local = threading.local()


def get_thread_client():
    if not hasattr(_thread_local, "sp"):
        _thread_local.sp = create_client(SUPABASE_URL, SUPABASE_KEY)
    return _thread_local.sp


def load_set(path: Path) -> set:
    if path.exists():
        return set(path.read_text(encoding="utf-8").splitlines())
    return set()


def save_set(path: Path, s: set):
    path.write_text("\n".join(s), encoding="utf-8")


def ensure_bucket(sp_client):
    try:
        buckets = [b.name for b in sp_client.storage.list_buckets()]
        if STORAGE_BUCKET not in buckets:
            sp_client.storage.create_bucket(STORAGE_BUCKET, options={"public": True})
            print(f"Created public storage bucket: {STORAGE_BUCKET}")
    except Exception as e:
        print(f"Bucket check warning: {e}")


def upload_one_image(rec: dict, uploaded_images: set) -> tuple[dict, str | None]:
    meta = dict(rec.get("metadata", {}) or {})
    if not UPLOAD_IMAGES_TO_STORAGE or rec.get("source_type") != "image_screenshot":
        return meta, None
    rel = meta.get("relative_path") or meta.get("filename")
    if not rel:
        return meta, None
    local_file = IMAGES_DIR / Path(rel).name
    if not local_file.exists():
        return meta, None

    storage_path = local_file.name
    sp = get_thread_client()
    if storage_path in uploaded_images:
        meta["image_url"] = sp.storage.from_(STORAGE_BUCKET).get_public_url(storage_path)
        return meta, None

    for attempt in range(3):
        try:
            with open(local_file, "rb") as f:
                sp.storage.from_(STORAGE_BUCKET).upload(
                    path=storage_path,
                    file=f,
                    file_options={"content-type": "image/jpeg", "upsert": "true"},
                )
            meta["image_url"] = sp.storage.from_(STORAGE_BUCKET).get_public_url(storage_path)
            return meta, storage_path
        except Exception as e:
            if attempt < 2:
                time.sleep(1 + attempt)
            else:
                print(f"Image upload failed ({local_file.name}): {e}")
    return meta, None


def main():
    if not SUPABASE_URL or not SUPABASE_KEY:
        print("ERROR: Please set SUPABASE_URL and SUPABASE_KEY in .env")
        return

    sp_client = create_client(SUPABASE_URL, SUPABASE_KEY)
    if UPLOAD_IMAGES_TO_STORAGE:
        ensure_bucket(sp_client)

    ingested_ids = load_set(PROGRESS_FILE)
    uploaded_images = load_set(IMAGES_DONE_FILE)
    print(f"Already ingested rows: {len(ingested_ids)}, uploaded images: {len(uploaded_images)}")

    records = []
    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            # Re-process image_screenshot if its image wasn't uploaded cleanly yet
            if r["id"] not in ingested_ids:
                records.append(r)
            elif r.get("source_type") == "image_screenshot":
                fname = Path((r.get("metadata") or {}).get("filename", "")).name
                if fname and fname not in uploaded_images:
                    records.append(r)

    print(f"Remaining to ingest/fix: {len(records)}")
    if not records:
        print("All records and images are already live in Supabase!")
        return

    BATCH_SIZE = 100
    with ThreadPoolExecutor(max_workers=5) as pool:
        for i in range(0, len(records), BATCH_SIZE):
            batch = records[i : i + BATCH_SIZE]
            results = list(pool.map(lambda r: upload_one_image(r, uploaded_images), batch))

            rows = []
            for b, (meta, newly_uploaded) in zip(batch, results):
                if newly_uploaded:
                    uploaded_images.add(newly_uploaded)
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
            save_set(PROGRESS_FILE, ingested_ids)
            save_set(IMAGES_DONE_FILE, uploaded_images)

            print(f"[{min(i + len(batch), len(records))} / {len(records)}] Upserted {len(rows)} records (images uploaded: {len(uploaded_images)}).")

    print("Done! All records and images are live in Supabase.")


if __name__ == "__main__":
    main()
