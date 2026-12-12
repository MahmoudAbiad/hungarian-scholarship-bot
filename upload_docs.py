import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "").strip()
DOCS_DIR = Path(r"D:\المنحة الهنغارية dataset_clean\documents")
STORAGE_BUCKET = "scholarship-docs"

if not SUPABASE_URL or not SUPABASE_KEY:
    print("ERROR: Set SUPABASE_URL and SUPABASE_KEY in .env")
    sys.exit(1)

sp = create_client(SUPABASE_URL, SUPABASE_KEY)

# 1. Ensure bucket exists and is public
try:
    buckets = [b.name for b in sp.storage.list_buckets()]
    if STORAGE_BUCKET not in buckets:
        sp.storage.create_bucket(STORAGE_BUCKET, options={"public": True})
        print(f"Created public storage bucket: {STORAGE_BUCKET}")
    else:
        print(f"Bucket {STORAGE_BUCKET} already exists.")
except Exception as e:
    print(f"Bucket check note: {e}")

# 2. Upload documents (skip huge files > 45MB if free tier limits apply, or upload all)
files = [f for f in DOCS_DIR.iterdir() if f.is_file()]
print(f"Total documents to upload: {len(files)}")

uploaded = 0
for idx, f in enumerate(files, 1):
    sz_mb = f.stat().st_size / (1024 * 1024)
    # Supabase free tier single-file limit is 50MB
    if sz_mb > 48:
        print(f"[{idx}/{len(files)}] Skipping {f.name} ({sz_mb:.1f} MB > 48MB limit)")
        continue

    content_type = "application/pdf" if f.suffix.lower() == ".pdf" else "application/octet-stream"
    storage_path = f.name

    try:
        with open(f, "rb") as file_data:
            sp.storage.from_(STORAGE_BUCKET).upload(
                path=storage_path,
                file=file_data,
                file_options={"content-type": content_type, "upsert": "true"}
            )
        public_url = sp.storage.from_(STORAGE_BUCKET).get_public_url(storage_path)

        # Update metadata in scholarship_vectors table
        # Find records where metadata->>'filename' == f.name
        # Note: in scholarship_vectors, metadata has 'filename': f.name
        res = sp.table("scholarship_vectors").select("id, metadata").filter("metadata->>filename", "eq", f.name).execute()
        if res.data:
            for row in res.data:
                meta = row.get("metadata", {}) or {}
                meta["doc_url"] = public_url
                sp.table("scholarship_vectors").update({"metadata": meta}).eq("id", row["id"]).execute()

        uploaded += 1
        print(f"[{idx}/{len(files)}] Uploaded & linked: {f.name} ({sz_mb:.2f} MB)")
    except Exception as e:
        print(f"[{idx}/{len(files)}] Error on {f.name}: {e}")

print(f"\nDone! Uploaded {uploaded} documents to Supabase Storage and updated database links.")
