"""Telegram bot: text and voice questions in, answers (plus PDF / Word on request) out.

Run locally:   python bot.py               (long polling, no public URL needed)
Run hosted:    set WEBHOOK_URL and PORT    (webhook mode, e.g. on Render)
"""
from __future__ import annotations

import asyncio
import html
import io
import logging
import os
import re
import tempfile

from dotenv import load_dotenv
from telegram import InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import (Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters)

load_dotenv()

from accountant.agent import Accountant, footer  # noqa: E402
from accountant.loader import load  # noqa: E402
from accountant.report import build_docx, build_pdf  # noqa: E402

logging.basicConfig(format="%(asctime)s %(levelname)s %(name)s: %(message)s", level=logging.INFO)
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("bot")

ACCOUNTANT = Accountant()
STT_MODEL = os.getenv("STT_MODEL", "whisper-large-v3-turbo")
SAMPLES = [
    "How much did Zomato pay us in October, and does it match our sales?",
    "Which vendors haven't we paid, and how much do we owe them?",
    "Which outlet did best last month?",
    "Compare Zomato payouts to sales for each outlet in October. Which gap is biggest?",
    "Which vendors are overdue, and what happens to cash if we pay them all this week?",
]
WANTS_FILE = re.compile(r"\b(pdf|word|docx|report|document|file)\b", re.I)


def to_html(md: str) -> str:
    t = html.escape(md, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<!\w)\*(?!\s)(.+?)(?<!\s)\*(?!\w)", r"<i>\1</i>", t)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"^#+\s*(.+)$", r"<b>\1</b>", t, flags=re.M)
    t = re.sub(r"^\s*[-*]\s+", "• ", t, flags=re.M)
    return t


def file_buttons(key: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup([[InlineKeyboardButton("📄 PDF", callback_data=f"pdf:{key}"),
                                  InlineKeyboardButton("📝 Word", callback_data=f"docx:{key}")]])


async def send_long(update: Update, text_html: str, markup=None):
    chunks, cur = [], ""
    for para in text_html.split("\n"):
        if len(cur) + len(para) + 1 > 3800:
            chunks.append(cur)
            cur = ""
        cur += para + "\n"
    chunks.append(cur)
    msg = None
    for i, c in enumerate(chunks):
        msg = await update.effective_message.reply_text(c, parse_mode=ParseMode.HTML, disable_web_page_preview=True,
                                                        reply_markup=markup if i == len(chunks) - 1 else None)
    return msg


# ------------------------------------------------------------------------- answers
async def answer(update: Update, ctx: ContextTypes.DEFAULT_TYPE, question: str):
    chat_id = update.effective_chat.id
    await ctx.bot.send_chat_action(chat_id, ChatAction.TYPING)
    reply = await asyncio.to_thread(ACCOUNTANT.answer, chat_id, question)
    body = reply.text + footer(reply.results)
    if not reply.verified:
        log.info("fallback to tool text: %s", reply.note)
    store = ctx.chat_data.setdefault("answers", {})
    key = str(len(store) + 1)
    store[key] = (question, reply.text, reply.results)
    if len(store) > 30:
        store.pop(next(iter(store)))
    markup = file_buttons(key) if reply.results else None
    await send_long(update, to_html(body), markup)
    if reply.results and WANTS_FILE.search(question):
        kind = "docx" if re.search(r"\b(word|docx)\b", question, re.I) else "pdf"
        await send_file(update.effective_chat.id, ctx, kind, key)


async def send_file(chat_id, ctx: ContextTypes.DEFAULT_TYPE, kind: str, key: str):
    store = ctx.chat_data.get("answers", {})
    if key not in store:
        await ctx.bot.send_message(chat_id, "That answer has expired. Ask again and I'll build the file.")
        return
    q, text, results = store[key]
    await ctx.bot.send_chat_action(chat_id, ChatAction.UPLOAD_DOCUMENT)
    builder = build_pdf if kind == "pdf" else build_docx
    data = await asyncio.to_thread(builder, q, text, results)
    name = re.sub(r"[^a-z0-9]+", "-", results[0].title.lower()).strip("-")[:50] + (".pdf" if kind == "pdf" else ".docx")
    await ctx.bot.send_document(chat_id, document=io.BytesIO(data), filename=name,
                                caption="Full tables, chart, sources and data flags.")


async def on_text(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await answer(update, ctx, update.effective_message.text)


async def on_voice(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not ACCOUNTANT.client:
        await update.effective_message.reply_text("Voice notes need an LLM key (GROQ_API_KEY) for transcription. Please type the question.")
        return
    voice = update.effective_message.voice or update.effective_message.audio
    f = await ctx.bot.get_file(voice.file_id)
    with tempfile.NamedTemporaryFile(suffix=".ogg") as tmp:
        await f.download_to_drive(tmp.name)

        def transcribe():
            with open(tmp.name, "rb") as fh:
                return ACCOUNTANT.client.audio.transcriptions.create(model=STT_MODEL, file=("voice.ogg", fh.read()),
                                                                     language="en", prompt="Zomato, Swiggy, Koramangala, Indiranagar, HSR Layout, Whitefield, Jayanagar, JP Nagar, Malleshwaram, Electronic City, vendors, payouts")
        try:
            tr = await asyncio.to_thread(transcribe)
        except Exception as e:
            log.warning("transcription failed: %s", e)
            await update.effective_message.reply_text("Sorry, I couldn't make out that voice note. Could you type it?")
            return
    text = (tr.text or "").strip()
    await update.effective_message.reply_text(f"🎙️ I heard: “{text}”")
    if text:
        await answer(update, ctx, text)


async def on_button(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    q = update.callback_query
    await q.answer()
    kind, _, key = q.data.partition(":")
    if kind == "ask":
        await answer(update, ctx, SAMPLES[int(key)])
    else:
        await send_file(q.message.chat_id, ctx, kind, key)


# ------------------------------------------------------------------------- commands
async def start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    kb = InlineKeyboardMarkup([[InlineKeyboardButton(s[:60], callback_data=f"ask:{i}")] for i, s in enumerate(SAMPLES)])
    await update.effective_message.reply_text(
        "👋 I'm the <b>Namma Oota Kitchens AI accountant</b>.\n\n"
        "Ask me anything about sales, Swiggy/Zomato payouts, vendor dues, bank and cash for <b>Sep–Nov 2026</b>, "
        "by typing or with a voice note. I work every answer out from the data when you ask, tell you where each number came from, "
        "and flag messy data. Tap 📄 PDF or 📝 Word under any answer for a file.\n\n"
        "Try one of these, or /help:", parse_mode=ParseMode.HTML, reply_markup=kb)


async def help_cmd(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.effective_message.reply_text(
        "<b>Things you can ask</b>\n"
        "• How much did Swiggy pay us in November? Does it match sales?\n"
        "• Compare Zomato payouts to sales for each outlet in October\n"
        "• Which outlet did best last month? And in September?\n"
        "• Which vendors are overdue? What if we pay them all this week?\n"
        "• How much do catering clients owe us?\n"
        "• Did all our UPI and card money reach the bank in October?\n"
        "• Which cashier had the biggest cash shortage?\n"
        "• What did we spend on purchases in November, by category?\n"
        "• What's wrong with the data?\n\n"
        "<b>Commands</b>\n/start – sample questions\n/flags – data problems found\n/reset – forget this conversation\n"
        "Add “as PDF” or “in Word” to any question to get a file.", parse_mode=ParseMode.HTML)


async def reset(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    ACCOUNTANT.reset(update.effective_chat.id)
    ctx.chat_data.clear()
    await update.effective_message.reply_text("Done, I've forgotten this conversation.")


async def flags(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await answer(update, ctx, "What problems did you find in the data?")


async def on_error(update, ctx: ContextTypes.DEFAULT_TYPE):
    log.exception("handler error", exc_info=ctx.error)
    if isinstance(update, Update) and update.effective_message:
        await update.effective_message.reply_text("Something went wrong on my side. Please try again, or rephrase the question.")


def main():
    token = os.environ["TELEGRAM_BOT_TOKEN"]
    load()  # read and check the workbook once at start-up
    log.info("Data loaded; LLM %s", f"on ({ACCOUNTANT.model})" if ACCOUNTANT.client else "off (keyword router)")
    app = Application.builder().token(token).concurrent_updates(True).build()
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("reset", reset))
    app.add_handler(CommandHandler("flags", flags))
    app.add_handler(CallbackQueryHandler(on_button))
    app.add_handler(MessageHandler(filters.VOICE | filters.AUDIO, on_voice))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_text))
    app.add_error_handler(on_error)
    url = os.getenv("WEBHOOK_URL")
    if url:
        port = int(os.getenv("PORT", "10000"))
        secret = re.sub(r"[^A-Za-z0-9_-]", "", token.split(":")[-1])[:64]
        app.run_webhook(listen="0.0.0.0", port=port, url_path=secret, webhook_url=f"{url.rstrip('/')}/{secret}",
                        secret_token=secret, drop_pending_updates=True)
    else:
        app.run_polling(drop_pending_updates=True)


if __name__ == "__main__":
    main()
