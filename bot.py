import html
import logging
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from supabase import create_client
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ParseMode
from telegram.error import BadRequest
from telegram.ext import (
    ApplicationBuilder,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

load_dotenv()

logging.basicConfig(
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# Configuration
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip()
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "").strip()
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
IMAGES_DIR = Path(os.environ.get("IMAGES_DIR", r"D:\المنحة الهنغارية dataset_clean\images_clean"))
DOCS_DIR = Path(os.environ.get("DOCS_DIR", r"D:\المنحة الهنغارية dataset_clean\documents"))
PORT = int(os.environ.get("PORT", "10000"))

sp_client = create_client(SUPABASE_URL, SUPABASE_KEY) if SUPABASE_URL and SUPABASE_KEY else None
ai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# Models
FAST_MODEL_CASCADE = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]

CHAT_MODEL_CASCADE = [
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]

SYSTEM_PROMPT = """أنت "مساعد المنحة الهنغارية للسوريين"، مساعد ذكي وموجز وخبير.
مهمتك إجابة سؤال الطالب بالاعتماد على سياق البيانات المرفق فقط.

قواعد الإجابة الصارمة:
1. الإيجاز والتركيز (مهم جداً): أجب على قدر السؤال المطلوب تماماً دون الدخول في تفاصيل واستطرادات إضافية لم يطلبها الطالب. تجنب كتابة مقالات طويلة.
2. لا تستخدم علامات Markdown الخاصة بعناوين الويب مثل (# أو ## أو ###)، ولا تستخدم النجوم (**) للخط العريض.
3. اكتب بلغة عربية فصحى طبيعية وبسيطة، واستخدم التعداد النقطي (•) إذا كانت الإجابة خطوات أو عناصر.
4. اذكر التواريخ، المتطلبات، أو أسماء الملفات بوضوح تام دون إحالة الطالب للموقع الرسمي إلا إذا كان سؤاله عن رابط التقديم تحديداً.
"""

PRESET_QUERIES = {
    "req_documents": "ما هي الأوراق والمستندات المطلوبة للتقديم على المنحة الهنغارية؟",
    "oxford_test": "ما هي تفاصيل ونماذج امتحان أوكسفورد للغة الإنجليزية؟",
    "medical_check": "ما هي شروط الفحص الطبي والتحاليل المطلوبة للمنحة الهنغارية؟",
    "syrian_partner": "كيف تتم مفاضلة وترشيح الشريك السوري (وزارة التعليم العالي)؟",
    "visa_steps": "ما هي خطوات فيزا الدراسة في هنغاريا وحجز موعد السفارة؟",
}

URL_RE = re.compile(r"https?://[^\s\)\]\>\"']+")


def markdown_to_telegram_html(text: str) -> str:
    """Clean markdown artifacts (##, **, *) and convert safely to Telegram-supported HTML."""
    # 1. Remove markdown headings like ### Title or ## Title
    text = re.sub(r"^[ \t]*#{1,6}[ \t]*(.*?)[ \t]*$", r"<b>\1</b>", text, flags=re.MULTILINE)

    # 2. Convert bold **text** or __text__ to <b>text</b>
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.*?)__", r"<b>\1</b>", text)

    # 3. Clean remaining isolated asterisks or hashes
    text = re.sub(r"(?<!\w)\*(?!\w)", "•", text)
    text = re.sub(r"#{2,}", "", text)

    # 4. Standardize bullet points
    text = re.sub(r"^[ \t]*[-*][ \t]+", "• ", text, flags=re.MULTILINE)

    # 5. Clean excessive blank lines
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


class HealthHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-type", "text/plain")
        self.end_headers()
        self.wfile.write(b"Hungarian Scholarship RAG Bot is running!")

    def log_message(self, format, *args):
        return


def start_health_server():
    server = HTTPServer(("0.0.0.0", PORT), HealthHandler)
    logger.info(f"Health-check HTTP server listening on port {PORT}")
    server.serve_forever()


def build_main_menu():
    keyboard = [
        [
            InlineKeyboardButton("📋 الشروط والمستندات", callback_data="q:req_documents"),
            InlineKeyboardButton("📝 امتحان أوكسفورد", callback_data="q:oxford_test"),
        ],
        [
            InlineKeyboardButton("🏥 الفحص الطبي", callback_data="q:medical_check"),
            InlineKeyboardButton("🇸🇾 الشريك السوري", callback_data="q:syrian_partner"),
        ],
        [
            InlineKeyboardButton("🛂 الفيزا والسفارة", callback_data="q:visa_steps"),
            InlineKeyboardButton("🌐 بوابة التقديم الرسمية", url="https://apply.stipendiumhungaricum.hu/"),
        ],
    ]
    return InlineKeyboardMarkup(keyboard)


def call_gemini_cascade(prompt: str, models: list[str]) -> str:
    last_err = None
    for model_name in models:
        try:
            res = ai_client.models.generate_content(model=model_name, contents=prompt)
            if res and res.text:
                return res.text
        except Exception as err:
            last_err = err
            logger.warning(f"Model {model_name} failed ({err}), trying next in cascade...")
    raise last_err or RuntimeError("All models in cascade failed")


def expand_query_bilingual(user_query: str) -> str:
    expand_prompt = (
        "Extract 4 to 7 specific search keywords and bilingual synonyms (Arabic + English) "
        "for searching a Hungarian Scholarship database.\n"
        "CRITICAL: NEVER include generic words like 'Stipendium', 'Hungaricum', 'Hungary', 'scholarship', "
        "'Syrian', 'Syria', 'منحة', 'هنغاريا', 'المجرية', 'السوريين', 'سوريا'.\n"
        "Focus ONLY on the specific topic (e.g. oxford, medical, AIDS, hepatitis, visa, embassy, GPA, deadline, "
        "اوكسفورد, طبي, ايدز, فيزا, سفارة, معدل, ترشيح).\n"
        "Return ONLY single-word or 2-word keywords separated by ' OR ' (no quotes, no markdown).\n"
        f"User question: {user_query}"
    )
    try:
        raw = call_gemini_cascade(expand_prompt, FAST_MODEL_CASCADE).strip()
        raw = re.sub(r"[\n\r\"'`*#]+", " ", raw).strip()
        # Strip any accidental generic terms
        stop = {"stipendium", "hungaricum", "hungary", "scholarship", "منحة", "هنغاريا", "المجرية", "السوريين"}
        parts = [p.strip() for p in re.split(r"\s+OR\s+", raw, flags=re.IGNORECASE) if p.strip() and p.strip().lower() not in stop]
        if parts:
            return " OR ".join(parts[:7])
    except Exception as e:
        logger.warning(f"Query expansion failed: {e}")

    words = [w for w in re.split(r"[^\w\u0600-\u06FF]+", user_query.strip()) if len(w) > 2]
    return " OR ".join(words[:6]) if words else user_query


def search_hybrid(user_query: str, expanded_fts_query: str) -> list[dict]:
    """Hybrid Search: Semantic Vector Similarity (match_documents) + Full-Text Search."""
    results = []
    seen_ids = set()

    def _add(rows):
        for r in rows or []:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                results.append(r)

    # 1. Semantic Vector Search (768d gemini-embedding-001)
    try:
        emb_res = ai_client.models.embed_content(
            model="gemini-embedding-001",
            contents=user_query,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        q_vec = emb_res.embeddings[0].values
        vec_res = sp_client.rpc(
            "match_documents",
            {"query_embedding": q_vec, "match_threshold": 0.45, "match_count": 6},
        ).execute()
        _add(vec_res.data)
    except Exception as e:
        logger.warning(f"Vector search warning: {e}")

    # 2. Full-Text Search (diverse per-type + ranked RPC)
    try:
        res = sp_client.rpc(
            "search_documents_fts",
            {"search_query": expanded_fts_query, "match_count": 5},
        ).execute()
        _add(res.data)
    except Exception as e:
        logger.warning(f"FTS search error: {e}")

    words = [w for w in re.split(r"[^\w\u0600-\u06FF]+", expanded_fts_query) if len(w) > 2 and w.upper() != "OR"]
    if words:
        pipe_q = " | ".join(words[:7])
        for st, lim in [("telegram_thread", 3), ("document", 2), ("image_screenshot", 2)]:
            try:
                r_st = (
                    sp_client.table("scholarship_vectors")
                    .select("id,source_type,content,metadata")
                    .text_search("content", pipe_q, options={"config": "simple"})
                    .eq("source_type", st)
                    .limit(lim)
                    .execute()
                )
                _add(r_st.data)
            except Exception as e:
                logger.warning(f"Per-type search ({st}) failed: {e}")

    return results[:10]


async def safe_reply_html(message_obj, text: str, reply_markup=None):
    """Send text with HTML formatting, falling back to plain text on any parser issue."""
    cleaned = markdown_to_telegram_html(text)
    try:
        await message_obj.reply_text(cleaned, parse_mode=ParseMode.HTML, reply_markup=reply_markup)
    except BadRequest as e:
        logger.warning(f"HTML parse failed ({e}), sending plain text...")
        # Strip all HTML tags as fallback
        plain = re.sub(r"<[^>]+>", "", cleaned)
        await message_obj.reply_text(plain, parse_mode=None, reply_markup=reply_markup)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    welcome_text = (
        "<b>مرحباً بك في بوت المنحة الهنغارية للسوريين! 🇭🇺🇸🇾</b>\n\n"
        "أنا مساعدك السريع والمباشر للإجابة عن استفسارات المنحة (الشروط، الأوراق وتصديقاتها، "
        "نماذج امتحان أوكسفورد، الفحص الطبي، والفيزا) مع توفير الملفات والصور التوضيحية.\n\n"
        "اختر من المواضيع السريعة أدناه أو اكتب سؤالك مباشرة:"
    )
    await safe_reply_html(update.message, welcome_text, reply_markup=build_main_menu())


async def answer_rag_query(chat_id: int, user_query: str, message_obj, context: ContextTypes.DEFAULT_TYPE):
    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    if not sp_client or not ai_client:
        await message_obj.reply_text("⚠️ إعدادات الخادم (Supabase / Gemini) غير مكتملة.")
        return

    try:
        # 1. Expand query into bilingual search terms
        search_q = expand_query_bilingual(user_query)
        logger.info(f"Hybrid search (FTS query: {search_q})")

        # 2. Hybrid Search (Vector similarity + FTS)
        retrieved_docs = search_hybrid(user_query, search_q)
        if not retrieved_docs:
            retrieved_docs = search_hybrid(user_query, user_query)

        if not retrieved_docs:
            await message_obj.reply_text(
                "عذراً، لم أجد معلومات كافية تطابق سؤالك في قاعدة البيانات حالياً. يمكنك صياغة السؤال بشكل مختلف أو الاختيار من القائمة:",
                reply_markup=build_main_menu(),
            )
            return

        context_parts = []
        image_url = None
        local_image = None
        doc_download_url = None
        doc_filename = None
        local_doc_file = None
        extracted_urls = []

        is_asking_for_file = any(kw in user_query.lower() for kw in ["ملف", "ملفات", "pdf", "نموذج", "نماذج", "استمارة", "تحميل", "كتاب", "اسئلة", "فحص"])

        for idx, doc in enumerate(retrieved_docs):
            content = doc["content"]
            context_parts.append(content[:2500])

            for u in URL_RE.findall(content):
                u_clean = u.rstrip(".,;:)")
                if u_clean not in extracted_urls and len(u_clean) < 120:
                    extracted_urls.append(u_clean)

            meta = doc.get("metadata", {}) or {}
            source_type = doc.get("source_type")

            # Check attached document
            if not doc_download_url and not local_doc_file:
                if source_type == "document" or meta.get("doc_url"):
                    if meta.get("doc_url"):
                        doc_download_url = meta["doc_url"]
                        doc_filename = meta.get("filename", "document.pdf")
                    elif meta.get("filename"):
                        fname = Path(meta["filename"]).name
                        candidate_doc = DOCS_DIR / fname
                        if candidate_doc.exists():
                            local_doc_file = candidate_doc
                            doc_filename = fname

            # Check screenshot image (top 2 results only to avoid unrelated screenshots)
            if idx < 2 and not image_url and not local_image and source_type == "image_screenshot":
                if meta.get("image_url"):
                    image_url = meta["image_url"]
                elif meta.get("relative_path") or meta.get("filename"):
                    candidate_img = IMAGES_DIR / Path(meta.get("relative_path") or meta["filename"]).name
                    if candidate_img.exists():
                        local_image = candidate_img

        context_str = "\n---\n".join(context_parts)
        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"السياق المتاح:\n{context_str}\n\n"
            f"سؤال الطالب: {user_query}\n\n"
            "اكتب إجابة دقيقة، مباشرة، وموجزة تجيب عن سؤاله فقط دون حشو وبدون علامات ## أو **:"
        )

        answer_text = call_gemini_cascade(prompt, CHAT_MODEL_CASCADE)

        # Dynamic inline keyboard buttons
        buttons = []
        if doc_download_url:
            clean_name = doc_filename.replace(".pdf", "")[:30]
            buttons.append([InlineKeyboardButton(f"📥 تحميل {clean_name} (PDF)", url=doc_download_url)])

        for idx, u in enumerate(extracted_urls[:2]):
            buttons.append([InlineKeyboardButton(f"🔗 رابط مرجعي #{idx + 1}", url=u)])

        buttons.append([
            InlineKeyboardButton("🌐 بوابة DreamApply", url="https://apply.stipendiumhungaricum.hu/"),
            InlineKeyboardButton("🏠 القائمة الرئيسية", callback_data="menu:home"),
        ])
        reply_markup = InlineKeyboardMarkup(buttons)

        # 1. Send clean screenshot photo if found
        if image_url:
            try:
                await context.bot.send_photo(
                    chat_id=chat_id,
                    photo=image_url,
                    caption="📸 لقطة شاشة توضيحية مرتبطة بسؤالك",
                )
            except Exception as e:
                logger.warning(f"Error sending photo URL: {e}")
        elif local_image:
            try:
                with open(local_image, "rb") as photo:
                    await context.bot.send_photo(
                        chat_id=chat_id,
                        photo=photo,
                        caption="📸 لقطة شاشة توضيحية مرتبطة بسؤالك",
                    )
            except Exception as e:
                logger.warning(f"Error sending local photo: {e}")

        # 2. If user specifically asked for a file and local doc exists, send the document directly
        if is_asking_for_file and local_doc_file and local_doc_file.stat().st_size < 48 * 1024 * 1024:
            try:
                with open(local_doc_file, "rb") as doc_f:
                    await context.bot.send_document(
                        chat_id=chat_id,
                        document=doc_f,
                        filename=local_doc_file.name,
                        caption=f"📄 ملف مرفق: {local_doc_file.name}"
                    )
            except Exception as e:
                logger.warning(f"Error sending document: {e}")

        # 3. Send text response safely chunked
        for i in range(0, len(answer_text), 4000):
            chunk = answer_text[i : i + 4000]
            is_last = i + 4000 >= len(answer_text)
            await safe_reply_html(
                message_obj,
                chunk,
                reply_markup=reply_markup if is_last else None,
            )

    except Exception as e:
        logger.error(f"Error handling query: {e}")
        await message_obj.reply_text("حدث خطأ مؤقت أثناء معالجة الطلب. يرجى المحاولة مرة أخرى بعد قليل.")


async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return
    await answer_rag_query(update.effective_chat.id, update.message.text, update.message, context)


async def handle_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    query = update.callback_query
    await query.answer()
    data = query.data or ""

    if data == "menu:home":
        await query.message.reply_text("اختر أحد المواضيع أو اكتب سؤالك مباشرة:", reply_markup=build_main_menu())
        return

    if data.startswith("q:"):
        key = data.split(":", 1)[1]
        preset_q = PRESET_QUERIES.get(key)
        if preset_q:
            await answer_rag_query(query.message.chat_id, preset_q, query.message, context)


def main():
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is missing in environment variables.")

    threading.Thread(target=start_health_server, daemon=True).start()

    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("help", start_command))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("🤖 Telegram Bot is running...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
