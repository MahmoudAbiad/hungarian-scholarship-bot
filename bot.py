import logging
import os
import re
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from supabase import create_client
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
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

# Fast models for query keyword expansion
FAST_MODEL_CASCADE = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]

# High-quality models for generating final Arabic answers
CHAT_MODEL_CASCADE = [
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]

SYSTEM_PROMPT = """أنت "مساعد المنحة الهنغارية للسوريين"، خبير متخصص وشامل في جميع تفاصيل منحة الحكومة المجرية (Stipendium Hungaricum).
لديك في السياق المرفق خلاصة تجارب آلاف الطلاب السوريين المقبولين، المستندات الرسمية، ونماذج امتحانات اللغة والقبول.

تعليمات الإجابة الأساسية:
1. كن كريماً ومفصلاً في تقديم المعلومات العملية: اشرح الخطوات، الشروط، التواريخ، متطلبات الأوراق، تصديقات وزارة الخارجية والعدلية، امتحان أوكسفورد، والفحص الطبي بكل وضوح وتفصيل.
2. لا تُحِل الطالب إلى "الموقع الرسمي" كبديل عن الإجابة؛ واجب دائماً من واقع البيانات المتوفرة في السياق، ولا تذكر الموقع الرسمي إلا إذا كان السؤال يطلب رابط التقديم تحديداً.
3. نسق إجابتك بطريقة احترافية:
   - استخدم نقاطاً مرتبة وعناوين فرعية واضحة.
   - أبرز النصائح والتحذيرات الهامة التي تفيد الطلاب السوريين خاصة.
4. إذا سأل الطالب عن نماذج أو ملفات أو أوراق، وضّح له محتواها واذكر له أسماء الملفات والنماذج المتوفرة لتسهيل الاستفادة منها.
"""

PRESET_QUERIES = {
    "req_documents": "ما هي الأوراق والمستندات المطلوبة للتقديم على المنحة الهنغارية للسوريين مع تفاصيل التصديقات؟",
    "oxford_test": "كل ما يتعلق بامتحان أوكسفورد للغة الإنجليزية (Oxford Placement Test): نماذج، أقسام، نصائح، وطريقة التحضير؟",
    "medical_check": "تفاصيل الفحص الطبي المطلوب للمنحة الهنغارية: التحاليل الإلزامية (الإيدز والكبد والسل)، أين تجرى في سوريا، والتصديق؟",
    "syrian_partner": "كيف تتم مفاضلة وترشيح الشريك السوري (وزارة التعليم العالي)، معايير القبول والمقابلات؟",
    "visa_steps": "خطوات استخراج فيزا الدراسة في هنغاريا (D-Visa) للسوريين، حجز موعد السفارة، وتجهيز الملف؟",
}

URL_RE = re.compile(r"https?://[^\s\)\]\>\"']+")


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
        "Extract 4 to 8 high-signal search keywords and bilingual synonyms (Arabic + English) "
        "for a Hungarian Scholarship (Stipendium Hungaricum) database search.\n"
        "Return ONLY keywords separated by ' OR ' (no quotes, no explanations, no markdown).\n"
        f"User question: {user_query}"
    )
    try:
        raw = call_gemini_cascade(expand_prompt, FAST_MODEL_CASCADE).strip()
        raw = re.sub(r"[\n\r\"'`*]+", " ", raw).strip()
        if raw and len(raw) < 250:
            return raw
    except Exception as e:
        logger.warning(f"Query expansion failed, using fallback keywords: {e}")

    words = [w for w in re.split(r"[^\w\u0600-\u06FF]+", user_query.strip()) if len(w) > 2]
    return " OR ".join(words[:6]) if words else user_query


def search_supabase_fts(query_str: str, match_count: int = 8) -> list[dict]:
    try:
        res = sp_client.rpc(
            "search_documents_fts",
            {"search_query": query_str, "match_count": match_count},
        ).execute()
        if res.data:
            return res.data
    except Exception as e:
        logger.warning(f"FTS search error for '{query_str}': {e}")

    words = [w for w in re.split(r"[^\w\u0600-\u06FF]+", query_str) if len(w) > 2 and w.upper() != "OR"]
    if not words:
        return []
    fallback_q = " OR ".join(words[:6])
    try:
        res2 = sp_client.rpc(
            "search_documents_fts",
            {"search_query": fallback_q, "match_count": match_count},
        ).execute()
        return res2.data or []
    except Exception as e:
        logger.warning(f"Fallback FTS search failed: {e}")
        return []


async def safe_reply_text(message_obj, text: str, reply_markup=None, parse_mode="Markdown"):
    try:
        await message_obj.reply_text(text, parse_mode=parse_mode, reply_markup=reply_markup)
    except BadRequest:
        await message_obj.reply_text(text, parse_mode=None, reply_markup=reply_markup)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    welcome_text = (
        "🎓 *مرحباً بك في بوت المنحة الهنغارية للسوريين!* 🇭🇺🇸🇾\n\n"
        "أنا مساعدك الشامل للإجابة عن كافة استفسارات المنحة (الشروط، الأوراق وتصديقاتها، "
        "نماذج وتحضيرات امتحان أوكسفورد، الفحص الطبي، والفيزا) مع توفير الملفات والنماذج والصور مباشرة!\n\n"
        "💡 *اختر من المواضيع السريعة أدناه أو اكتب سؤالك مباشرة:*"
    )
    await safe_reply_text(update.message, welcome_text, reply_markup=build_main_menu())


async def answer_rag_query(chat_id: int, user_query: str, message_obj, context: ContextTypes.DEFAULT_TYPE):
    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    if not sp_client or not ai_client:
        await message_obj.reply_text("⚠️ إعدادات الخادم (Supabase / Gemini) غير مكتملة.")
        return

    try:
        # 1. Expand query into bilingual search terms
        search_q = expand_query_bilingual(user_query)
        logger.info(f"FTS query: {search_q}")

        # 2. Search database (higher recall: match_count=8)
        retrieved_docs = search_supabase_fts(search_q, match_count=8)
        if not retrieved_docs:
            retrieved_docs = search_supabase_fts(user_query, match_count=8)

        if not retrieved_docs:
            await message_obj.reply_text(
                "عذراً، لم أجد معلومات كافية تطابق سؤالك في قاعدة البيانات حالياً. يمكنك تجربة صياغة السؤال بشكل مختلف أو الاختيار من القائمة:",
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

        is_asking_for_file = any(kw in user_query.lower() for kw in ["ملف", "ملفات", "pdf", "نموذج", "نماذج", "استمارة", "تحميل", "كتاب", "اسئلة"])

        for idx, doc in enumerate(retrieved_docs):
            content = doc["content"]
            context_parts.append(content[:3000])

            # Extract external links
            for u in URL_RE.findall(content):
                u_clean = u.rstrip(".,;:)")
                if u_clean not in extracted_urls and len(u_clean) < 120:
                    extracted_urls.append(u_clean)

            meta = doc.get("metadata", {}) or {}
            source_type = doc.get("source_type")

            # Check if there is an attached document (PDF/Word)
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

            # Check screenshot image (priority in top 3 results)
            if idx < 3 and not image_url and not local_image and source_type == "image_screenshot":
                if meta.get("image_url"):
                    image_url = meta["image_url"]
                elif meta.get("relative_path") or meta.get("filename"):
                    candidate_img = IMAGES_DIR / Path(meta.get("relative_path") or meta["filename"]).name
                    if candidate_img.exists():
                        local_image = candidate_img

        context_str = "\n---\n".join(context_parts)
        prompt = f"{SYSTEM_PROMPT}\n\nالسياق المتوفر من قاعدة البيانات والملفات:\n{context_str}\n\nسؤال الطالب:\n{user_query}\n\nالإجابة التفصيلية الشاملة:"

        answer_text = call_gemini_cascade(prompt, CHAT_MODEL_CASCADE)

        # Dynamic inline keyboard buttons
        buttons = []
        if doc_download_url:
            buttons.append([InlineKeyboardButton(f"📥 تحميل {doc_filename[:35]} (PDF)", url=doc_download_url)])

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

        # 2. If user specifically asked for a file/model and local doc exists, send the document directly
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
            await safe_reply_text(
                message_obj,
                chunk,
                reply_markup=reply_markup if is_last else None,
                parse_mode="Markdown" if is_last else None,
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
