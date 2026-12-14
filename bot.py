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
from telegram import (
    BotCommand,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Update,
)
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

# High-speed, high-quality models cascade for direct answer generation
CHAT_MODEL_CASCADE = [
    "gemini-3.5-flash",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-flash-latest",
]

SYSTEM_PROMPT = """أنت "مساعد المنحة الهنغارية للسوريين"، مساعد خبير، دقيق ومباشر.
مهمتك إجابة أسئلة الطلاب بالاعتماد على سياق البيانات المرفق واللوائح الرسمية للمنحة.

قواعد المنحة الأساسية (يجب الانتباه لها دائماً):
1. التقديم للطلاب الجامعيين غير المتخرجين (سنة أولى/ثانية/ثالثة):
   • نعم، يحق لأي طالب جامعي لم يتخرج بعد التقديم على المنحة الهنغارية!
   • يتقدم الطالب على مرحلة البكالوريوس (Bachelor) من جديد أو برامج One-Tier Master (OTM مثل الطب البشري، طب الأسنان، الصيدلة) بالاعتماد على شهادته الثانوية العامة (البكالوريا).
   • المنحة لا تشترط التخرج إلا إذا كان الطالب يريد التقديم على مرحلة الماجستير (Master). أما التقديم على بكالوريوس فيحق للجميع بالشهادة الثانوية بصرف النظر عن سنته الجامعية الحالية. وضّح هذا التمييز دائماً بدقة لأي طالب جامعي يسأل إن كان يحق له التقديم.
2. أولوية المعلومات:
   • اعتمد دائماً على أحدث التعليمات والسنوات الأحدث (2025/2026 ثم 2024)، والقرارات الرسمية الموثقة.
3. التنسيق والإيجاز:
   • أجب على قدر السؤال بدقة مع توضيح الحلول المتاحة.
   • لا تستخدم علامات Markdown الخاصة بعناوين الويب مثل (# أو ## أو ###)، ولا تستخدم النجوم (**) للخط العريض.
   • اكتب بلغة عربية فصحى طبيعية وبسيطة، واستخدم التعداد النقطي (•) للخطوات أو الشروط.
   • لا تحل الطالب للموقع الرسمي إلا إذا سأل عن رابط التقديم تحديداً.
"""

PRESET_QUERIES = {
    "req_documents": "ما هي الأوراق والمستندات المطلوبة للتقديم على المنحة الهنغارية مع شروط التصديقات؟",
    "oxford_test": "ما هي تفاصيل امتحان أوكسفورد للغة الإنجليزية، أقسامه، ونماذج التدريب؟",
    "medical_check": "ما هي شروط الفحص الطبي والتحاليل المطلوبة (إيدز، كبد، سل) وأماكن إجرائها في سوريا؟",
    "syrian_partner": "كيف تتم مفاضلة وترشيح الشريك السوري (وزارة التعليم العالي) ومواعيد المقابلات؟",
    "visa_steps": "ما هي خطوات التقديم على فيزا الدراسة في هنغاريا (D-Visa) وحجز موعد السفارة؟",
}

URL_RE = re.compile(r"https?://[^\s\)\]\>\"']+")


def markdown_to_telegram_html(text: str) -> str:
    """Clean markdown artifacts (##, **, *) and convert safely to Telegram-supported HTML."""
    text = re.sub(r"^[ \t]*#{1,6}[ \t]*(.*?)[ \t]*$", r"<b>\1</b>", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"__(.*?)__", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\w)\*(?!\w)", "•", text)
    text = re.sub(r"#{2,}", "", text)
    text = re.sub(r"^[ \t]*[-*][ \t]+", "• ", text, flags=re.MULTILINE)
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
            InlineKeyboardButton("🌐 بوابة DreamApply", url="https://apply.stipendiumhungaricum.hu/"),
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


def search_hybrid_fast(user_query: str) -> list[dict]:
    """Streamlined search: Vector Similarity (Dense Semantic) + direct keyword FTS fallback."""
    results = []
    seen_ids = set()

    def _add(rows):
        for r in rows or []:
            if r["id"] not in seen_ids:
                seen_ids.add(r["id"])
                results.append(r)

    # 1. Semantic Vector Search (Direct 768d embedding via Gemini in ~1.2s)
    try:
        emb_res = ai_client.models.embed_content(
            model="gemini-embedding-001",
            contents=user_query,
            config=types.EmbedContentConfig(output_dimensionality=768),
        )
        q_vec = emb_res.embeddings[0].values
        vec_res = sp_client.rpc(
            "match_documents",
            {"query_embedding": q_vec, "match_threshold": 0.40, "match_count": 5},
        ).execute()
        _add(vec_res.data)
    except Exception as e:
        logger.warning(f"Vector search note: {e}")

    # 2. Fast direct FTS keywords (no extra LLM call, saves 2-3 seconds)
    stop = {"ما", "هي", "هو", "شو", "كيف", "من", "عن", "في", "على", "هل", "الى", "إلى", "بدنا", "بدي", "ممكن", "أين", "وين"}
    words = [w for w in re.split(r"[^\w\u0600-\u06FF]+", user_query.strip()) if len(w) > 2 and w.lower() not in stop]
    if words:
        pipe_q = " | ".join(words[:6])
        try:
            # Query specific document/image types if vector had few results
            for st, lim in [("document", 2), ("image_screenshot", 2), ("telegram_thread", 2)]:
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
            logger.warning(f"Fast FTS search failed: {e}")

    return results[:6]


async def safe_reply_html(message_obj, text: str, reply_markup=None):
    cleaned = markdown_to_telegram_html(text)
    try:
        await message_obj.reply_text(cleaned, parse_mode=ParseMode.HTML, reply_markup=reply_markup)
    except BadRequest as e:
        logger.warning(f"HTML parse failed ({e}), sending plain text...")
        plain = re.sub(r"<[^>]+>", "", cleaned)
        await message_obj.reply_text(plain, parse_mode=None, reply_markup=reply_markup)


async def safe_edit_html(message_obj, text: str, reply_markup=None):
    cleaned = markdown_to_telegram_html(text)
    try:
        await message_obj.edit_text(cleaned, parse_mode=ParseMode.HTML, reply_markup=reply_markup)
    except BadRequest:
        plain = re.sub(r"<[^>]+>", "", cleaned)
        await message_obj.edit_text(plain, parse_mode=None, reply_markup=reply_markup)


async def start_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    welcome_text = (
        "<b>مرحباً بك في بوت المنحة الهنغارية للسوريين! 🇭🇺🇸🇾</b>\n\n"
        "أنا مساعدك السريع للإجابة عن استفسارات المنحة (الشروط، الأوراق وتصديقاتها، "
        "نماذج امتحان أوكسفورد، الفحص الطبي، والفيزا) مع إرفاق الملفات والصور التوضيحية.\n\n"
        "اختر من المواضيع السريعة أدناه، أو استخدم زر <b>القائمة (Menu)</b> بجانب خانة الكتابة، أو اكتب سؤالك مباشرة:"
    )
    await safe_reply_html(update.message, welcome_text, reply_markup=build_main_menu())


async def menu_command(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await safe_reply_html(
        update.message,
        "<b>📌 القائمة الرئيسية للمواضيع السريعة:</b>",
        reply_markup=build_main_menu(),
    )


async def answer_rag_query(chat_id: int, user_query: str, original_msg_obj, context: ContextTypes.DEFAULT_TYPE):
    # Send interactive loading placeholder immediately
    status_msg = await original_msg_obj.reply_text("⏳ <i>جاري البحث في قاعدة البيانات وتوليد الإجابة...</i>", parse_mode=ParseMode.HTML)
    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    if not sp_client or not ai_client:
        await status_msg.edit_text("⚠️ إعدادات الخادم (Supabase / Gemini) غير مكتملة.")
        return

    try:
        # Fast Streamlined Hybrid Search (Direct Vector + Keyword fallback)
        retrieved_docs = search_hybrid_fast(user_query)

        if not retrieved_docs:
            await status_msg.edit_text(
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
            # Concise context chunks (max 1500 chars) for faster LLM response
            context_parts.append(content[:1500])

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

            # Check screenshot image (top 2 results only)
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

        # 3. Edit the loading placeholder with the final answer smoothly
        if len(answer_text) <= 4000:
            await safe_edit_html(status_msg, answer_text, reply_markup=reply_markup)
        else:
            # If long, edit first chunk and send remaining
            first_chunk = answer_text[:4000]
            await safe_edit_html(status_msg, first_chunk)
            for i in range(4000, len(answer_text), 4000):
                chunk = answer_text[i : i + 4000]
                is_last = i + 4000 >= len(answer_text)
                await safe_reply_html(
                    original_msg_obj,
                    chunk,
                    reply_markup=reply_markup if is_last else None,
                )

    except Exception as e:
        logger.error(f"Error handling query: {e}")
        await status_msg.edit_text("حدث خطأ مؤقت أثناء معالجة الطلب. يرجى المحاولة مرة أخرى بعد قليل.")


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


async def post_init(application):
    """Register persistent Telegram Bot Menu Commands button."""
    commands = [
        BotCommand("start", "بدء المحادثة والترحيب 🚀"),
        BotCommand("menu", "القائمة الرئيسية للأزرار السريعة 📌"),
        BotCommand("help", "المساعدة وكيفية استخدام البوت 💡"),
    ]
    await application.bot.set_my_commands(commands)
    logger.info("Bot menu commands registered successfully!")


def main():
    if not TELEGRAM_BOT_TOKEN:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is missing in environment variables.")

    threading.Thread(target=start_health_server, daemon=True).start()

    app = ApplicationBuilder().token(TELEGRAM_BOT_TOKEN).post_init(post_init).build()
    app.add_handler(CommandHandler("start", start_command))
    app.add_handler(CommandHandler("menu", menu_command))
    app.add_handler(CommandHandler("help", start_command))
    app.add_handler(CallbackQueryHandler(handle_callback))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))

    logger.info("🤖 Telegram Bot is running with instant loading & persistent menu...")
    app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
