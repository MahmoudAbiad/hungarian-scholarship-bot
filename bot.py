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
PORT = int(os.environ.get("PORT", "10000"))

sp_client = create_client(SUPABASE_URL, SUPABASE_KEY) if SUPABASE_URL and SUPABASE_KEY else None
ai_client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None

# Fast models for query keyword expansion
FAST_MODEL_CASCADE = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]

# High-quality models for generating final Arabic answers (with automatic fallback)
CHAT_MODEL_CASCADE = [
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]

SYSTEM_PROMPT = """أنت المساعد الذكي الرسمي للمنحة الهنغارية (Stipendium Hungaricum) المخصص للطلاب السوريين.
مهمتك إجابة أسئلة الطلاب بدقة وموضوعية ووضوح، بالاعتماد على السياق المرفق من تجارب الطلاب والملفات الرسمية فقط.

قواعد الإجابة:
1. أجب باللغة العربية الفصحى المبسطة وبأسلوب منسق ومشجع (عناوين واضحة، نقاط مرتبة، ورموز تعبيرية خفيفة).
2. ركّز على التفاصيل العملية المهمة للسوريين (مثل: التصديقات، ترشيح وزارة التعليم العالي، منصة DreamApply، فحص الإيدز/السل، امتحان أوكسفورد).
3. إذا وردت روابط رسمية أو تواريخ في السياق، اذكرها بدقة.
4. لا تخترع أي معلومة أو شرط غير موجود في السياق؛ وإذا كان السياق ناقصاً، نبّه الطالب بلطف ووجّهه للتحقق من الموقع الرسمي للمنحة.
5. تجنّب الإطالة المملة؛ اجعل الإجابة مركزة ومباشرة ومفيدة.
"""

PRESET_QUERIES = {
    "req_documents": "ما هي الأوراق والمستندات المطلوبة للتقديم على المنحة الهنغارية للسوريين؟",
    "oxford_test": "كيف يتم امتحان أوكسفورد لتحديد المستوى (Oxford Placement Test) وما هي نصائحه وأقسامه؟",
    "medical_check": "ما هي شروط التقرير الطبي وفحص الإيدز المطلوبة للمنحة الهنغارية في سوريا؟",
    "syrian_partner": "كيف تتم عملية الترشيح ومفاضلة الشريك السوري عبر وزارة التعليم العالي؟",
    "visa_steps": "ما هي خطوات التقديم على فيزا هنغاريا وموعد السفارة بعد القبول؟",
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
    """Use fast Gemini model to expand Arabic/English query into websearch_to_tsquery OR keywords."""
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


def search_supabase_fts(query_str: str, match_count: int = 7) -> list[dict]:
    """Run FTS search with automatic sanitized fallback if zero results or syntax issue."""
    try:
        res = sp_client.rpc(
            "search_documents_fts",
            {"search_query": query_str, "match_count": match_count},
        ).execute()
        if res.data:
            return res.data
    except Exception as e:
        logger.warning(f"FTS search error for '{query_str}': {e}")

    # Fallback: clean words joined with OR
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
        # Fallback to plain text if Markdown entities are unbalanced
        await message_obj.reply_text(text, parse_mode=None, reply_markup=reply_markup)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    welcome_text = (
        "🎓 *مرحباً بك في بوت المنحة الهنغارية للسوريين!* 🇭🇺🇸🇾\n\n"
        "أنا مساعدك الذكي للإجابة عن كافة استفسارات التقديم، شروط المنحة، امتحان أوكسفورد، "
        "الفحص الطبي، والمستندات المطلوبة مع لقطات شاشة توضيحية وأزرار سريعة.\n\n"
        "💡 *اختر من المواضيع الشائعة أدناه أو اكتب سؤالك مباشرة:*"
    )
    await safe_reply_text(update.message, welcome_text, reply_markup=build_main_menu())


async def answer_rag_query(chat_id: int, user_query: str, message_obj, context: ContextTypes.DEFAULT_TYPE):
    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    if not sp_client or not ai_client:
        await message_obj.reply_text("⚠️ إعدادات الخادم (Supabase / Gemini) غير مكتملة.")
        return

    try:
        # 1. Expand query into bilingual Arabic+English keywords
        search_q = expand_query_bilingual(user_query)
        logger.info(f"FTS query: {search_q}")

        # 2. Search Supabase
        retrieved_docs = search_supabase_fts(search_q, match_count=7)
        if not retrieved_docs:
            # Try raw user query words directly
            retrieved_docs = search_supabase_fts(user_query, match_count=7)

        if not retrieved_docs:
            await message_obj.reply_text(
                "عذراً، لم أجد معلومات مؤكدة كافية حول سؤالك في قاعدة البيانات. يمكنك زيارة موقع المنحة الرسمي أو اختيار أحد المواضيع:",
                reply_markup=build_main_menu(),
            )
            return

        context_parts = []
        image_url = None
        local_image = None
        extracted_urls = []

        for idx, doc in enumerate(retrieved_docs):
            content = doc["content"]
            context_parts.append(content[:2800])
            for u in URL_RE.findall(content):
                u_clean = u.rstrip(".,;:)")
                if u_clean not in extracted_urls and len(u_clean) < 120:
                    extracted_urls.append(u_clean)

            # Only attach screenshot if it's among top 4 relevant results
            meta = doc.get("metadata", {}) or {}
            if idx < 4 and not image_url and not local_image and doc.get("source_type") == "image_screenshot":
                if meta.get("image_url"):
                    image_url = meta["image_url"]
                else:
                    rel_path = meta.get("relative_path") or meta.get("filename")
                    if rel_path:
                        candidate = IMAGES_DIR / Path(rel_path).name
                        if candidate.exists():
                            local_image = candidate

        context_str = "\n---\n".join(context_parts)
        prompt = f"{SYSTEM_PROMPT}\n\nالسياق المتاح:\n{context_str}\n\nسؤال الطالب:\n{user_query}\n\nالإجابة:"

        answer_text = call_gemini_cascade(prompt, CHAT_MODEL_CASCADE)

        # Build dynamic inline buttons
        buttons = []
        for idx, u in enumerate(extracted_urls[:2]):
            buttons.append([InlineKeyboardButton(f"🔗 رابط مرجعي #{idx + 1}", url=u)])
        buttons.append([
            InlineKeyboardButton("🌐 بوابة DreamApply", url="https://apply.stipendiumhungaricum.hu/"),
            InlineKeyboardButton("🏠 القائمة الرئيسية", callback_data="menu:home"),
        ])
        reply_markup = InlineKeyboardMarkup(buttons)

        # Send clean screenshot if matched
        if image_url:
            try:
                await context.bot.send_photo(
                    chat_id=chat_id,
                    photo=image_url,
                    caption="📸 لقطة شاشة توضيحية مرتبطة بسؤالك",
                )
            except Exception as img_err:
                logger.warning(f"Failed sending image URL: {img_err}")
        elif local_image:
            with open(local_image, "rb") as photo:
                await context.bot.send_photo(
                    chat_id=chat_id,
                    photo=photo,
                    caption="📸 لقطة شاشة توضيحية مرتبطة بسؤالك",
                )

        # Send answer safely (chunked for Telegram 4096-char limit)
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
