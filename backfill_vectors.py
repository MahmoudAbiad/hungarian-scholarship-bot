import os
import re
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
from supabase import create_client

load_dotenv()

SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "").strip()
_keys_raw = os.environ.get("GEMINI_API_KEYS") or os.environ.get("GEMINI_API_KEY", "")
GEMINI_API_KEYS = [k.strip() for k in _keys_raw.split(",") if k.strip()]

RETRY_DELAY_RE = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)
BATCH_SIZE = 20
MAX_CHARS = 800


def main():
    sp = create_client(SUPABASE_URL, SUPABASE_KEY)
    ai_clients = [genai.Client(api_key=k) for k in GEMINI_API_KEYS]
    key_idx = 0

    priority_types = ["document", "image_screenshot", "telegram_thread", "telegram_post"]
    total_updated = 0

    for st in priority_types:
        print(f"\n=== Backfilling vectors for source_type={st} ===")
        while True:
            rows = (
                sp.table("scholarship_vectors")
                .select("id,content")
                .eq("source_type", st)
                .is_("embedding", "null")
                .limit(BATCH_SIZE)
                .execute()
                .data
            )
            if not rows:
                print(f"Finished all {st} rows!")
                break

            texts = [r["content"][:MAX_CHARS] for r in rows]
            client = ai_clients[key_idx % len(ai_clients)]

            try:
                res = client.models.embed_content(
                    model="gemini-embedding-001",
                    contents=texts,
                    config=types.EmbedContentConfig(output_dimensionality=768),
                )
                for r, emb in zip(rows, res.embeddings):
                    sp.table("scholarship_vectors").update({"embedding": emb.values}).eq("id", r["id"]).execute()

                total_updated += len(rows)
                print(f"[{st}] Updated {len(rows)} rows (session total: {total_updated})")

                if len(ai_clients) == 1:
                    time.sleep(13)  # ~92 items/min safely under 100/min free tier
                else:
                    key_idx += 1
                    time.sleep(1)

            except Exception as e:
                err_str = str(e)
                if len(ai_clients) > 1:
                    key_idx += 1
                    time.sleep(2)
                    continue
                m = RETRY_DELAY_RE.search(err_str)
                wait_sec = int(float(m.group(1))) + 3 if m else 30
                print(f"Rate limit on {st}. Waiting {wait_sec}s...")
                time.sleep(wait_sec)


if __name__ == "__main__":
    main()
