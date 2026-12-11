"""Telegram bot. Handlers stay thin: blocking work runs in threads via service.py."""

import asyncio
import hashlib
import logging

from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup, LinkPreviewOptions, Update
from telegram.constants import ChatAction, ParseMode
from telegram.error import BadRequest, Forbidden, NetworkError, TelegramError
from telegram.ext import Application, CallbackQueryHandler, CommandHandler, ContextTypes, MessageHandler, filters
from telegram.request import HTTPXRequest

from . import config, db, llm, service
from .match import Match, card_html

log = logging.getLogger(__name__)

NO_PREVIEW = LinkPreviewOptions(is_disabled=True)
# The library defaults (5 s) are too short for slow home connections to api.telegram.org.
TIMEOUTS = {"connect_timeout": 20, "read_timeout": 30, "write_timeout": 30, "pool_timeout": 10}
RETRIES, RETRY_DELAY = 3, 2.0

WELCOME = (
    "Hi! I'm Matchwise, your job-search agent.\n\n"
    "1. Send me your resume as a PDF.\n"
    "2. Tell me what you want and what you'd never take (e.g. \"backend or ML internships, Bengaluru or remote, no sales\").\n"
    "3. Every morning I send a few jobs that fit, each with the reason it fits and what's missing.\n\n"
    "Commands: /matches find jobs now · /prefs what I know · /delete erase your data"
)


async def retry(fn, *args, **kwargs):
    """Retry Telegram calls on network errors. A timed-out send may have arrived, so a rare duplicate beats a lost message."""
    for attempt in range(RETRIES):
        try:
            return await fn(*args, **kwargs)
        except BadRequest:  # our request is wrong; retrying won't help
            raise
        except NetworkError:  # includes TimedOut
            if attempt == RETRIES - 1:
                raise
            await asyncio.sleep(RETRY_DELAY * (attempt + 1))


async def reply(update: Update, text: str, **kwargs):
    return await retry(update.effective_message.reply_text, text, **kwargs)


async def typing(bot: Bot, chat_id: int) -> None:
    try:  # cosmetic; never fail a handler over it
        await bot.send_chat_action(chat_id, ChatAction.TYPING)
    except TelegramError:
        pass


async def send_matches(bot: Bot, chat_id: int, pairs: list[tuple[int, Match]]) -> None:
    for i, (match_id, m) in enumerate(pairs):
        buttons = InlineKeyboardMarkup([[
            InlineKeyboardButton("👍 Good match", callback_data=f"fb:{match_id}:1"),
            InlineKeyboardButton("👎 Not for me", callback_data=f"fb:{match_id}:-1"),
        ]])
        try:
            await retry(bot.send_message, chat_id, card_html(m), parse_mode=ParseMode.HTML, reply_markup=buttons, link_preview_options=NO_PREVIEW)
        except TelegramError:
            # Undelivered matches are forgotten, so they can be sent next time instead of being lost.
            await asyncio.to_thread(service.forget_matches, [mid for mid, _ in pairs[i:]])
            raise


def _who(update: Update) -> tuple[int, str | None]:
    u = update.effective_user
    return u.id, u.full_name


async def start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    tg_id, name = _who(update)
    await asyncio.to_thread(_ensure_user, tg_id, name)
    await reply(update, WELCOME)


def _ensure_user(tg_id: int, name: str | None) -> None:
    with db.connect() as conn:
        service.get_or_create_user(conn, tg_id, name)


async def help_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await reply(update, WELCOME)


async def on_pdf(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    tg_id, name = _who(update)
    doc = update.effective_message.document
    if doc.file_size and doc.file_size > 5_000_000:
        await reply(update, "That file is over 5 MB. Please send a smaller PDF.")
        return
    await reply(update, "Reading your resume…")
    await typing(context.bot, update.effective_chat.id)
    data = bytes(await (await doc.get_file()).download_as_bytearray())
    try:
        profile = await asyncio.to_thread(service.save_resume, tg_id, name, data)
    except service.ResumeError as e:
        await reply(update, str(e))
        return
    except llm.RateLimited:
        await reply(update, "I've hit my free AI limit for the moment. Please send the PDF again in a few minutes.")
        return
    except llm.LLMError:
        await reply(update, "I couldn't process that resume right now. Please try again.")
        return
    skills = ", ".join(s["name"] for s in profile["skills"][:10])
    await reply(update, 
        f"Got it: {profile['headline']}\nSkills I see: {skills}\n\n"
        "Now tell me what you want and what you'd never take. For example: "
        "\"backend or ML roles, Bengaluru or remote, internships only, no fintech\"."
    )


async def on_other_file(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await reply(update, "Please send your resume as a PDF file.")


async def on_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    tg_id, name = _who(update)
    await typing(context.bot, update.effective_chat.id)
    answer, pairs = await asyncio.to_thread(service.chat, tg_id, name, update.effective_message.text)
    try:
        await reply(update, answer, link_preview_options=NO_PREVIEW)
    except TelegramError:
        await asyncio.to_thread(service.forget_matches, [mid for mid, _ in pairs])
        raise
    await send_matches(context.bot, update.effective_chat.id, pairs)


async def matches_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    tg_id, _ = _who(update)
    if not await asyncio.to_thread(service.has_resume, tg_id):
        await reply(update, "Send me your resume as a PDF first.")
        return
    await reply(update, "Looking…")
    await typing(context.bot, update.effective_chat.id)
    try:
        pairs = await asyncio.to_thread(service.find_and_save, tg_id)
        if not pairs:  # nothing passes every filter: show the closest jobs, each labelled with the filter it breaks
            pairs = await asyncio.to_thread(service.find_and_save, tg_id, True)
            if pairs:
                await reply(update, "Nothing fits all your filters right now, so here are the closest jobs outside them. "
                                    "Tell me if you want to change a filter.")
    except llm.RateLimited:
        await reply(update, "I've hit my free AI limit for the moment. Please try again later.")
        return
    if not pairs:
        report = await asyncio.to_thread(service.filter_report, tg_id)
        await reply(update, f"Nothing good enough right now ({report}). New jobs arrive every morning.")
        return
    await send_matches(context.bot, update.effective_chat.id, pairs)


async def prefs_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    tg_id, _ = _who(update)
    await reply(update, await asyncio.to_thread(service.prefs_text, tg_id))


async def delete_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    tg_id, _ = _who(update)
    gone = await asyncio.to_thread(service.delete_user, tg_id)
    await reply(update, "Deleted your resume, preferences, matches and chat history." if gone else "I had no data for you.")


async def on_feedback(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    query = update.callback_query
    await query.answer()
    try:
        _, match_id, value = query.data.split(":")
        match_id, value = int(match_id), int(value)
    except ValueError:
        return
    if value not in (1, -1) or not await asyncio.to_thread(service.set_feedback, query.from_user.id, match_id, value):
        return
    label = "👍 Noted, thanks" if value == 1 else "👎 Noted"
    await retry(query.edit_message_reply_markup, InlineKeyboardMarkup([[InlineKeyboardButton(label, callback_data="noop")]]))
    if value == -1:
        await retry(context.bot.send_message, query.from_user.id, "What was wrong with it? Tell me and I'll remember it (optional).")


async def on_noop(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.callback_query.answer()


async def on_error(update: object, context: ContextTypes.DEFAULT_TYPE) -> None:
    log.error("update failed", exc_info=context.error)
    if isinstance(update, Update) and update.effective_message:
        try:
            await update.effective_message.reply_text("Something went wrong on my side. Please try again.")
        except Exception:
            pass


def build_app() -> Application:
    token = config.require("TELEGRAM_BOT_TOKEN", config.TELEGRAM_BOT_TOKEN)
    app = (Application.builder().token(token).concurrent_updates(8)
           .connect_timeout(TIMEOUTS["connect_timeout"]).read_timeout(TIMEOUTS["read_timeout"])
           .write_timeout(TIMEOUTS["write_timeout"]).pool_timeout(TIMEOUTS["pool_timeout"])
           .get_updates_connect_timeout(TIMEOUTS["connect_timeout"]).get_updates_read_timeout(TIMEOUTS["read_timeout"])
           .build())
    app.add_handler(CommandHandler("start", start))
    app.add_handler(CommandHandler("help", help_cmd))
    app.add_handler(CommandHandler("matches", matches_cmd))
    app.add_handler(CommandHandler("prefs", prefs_cmd))
    app.add_handler(CommandHandler("delete", delete_cmd))
    new = filters.UpdateType.MESSAGE  # ignore edited messages, so an edit never re-runs the agent
    app.add_handler(MessageHandler(new & filters.Document.PDF, on_pdf))
    app.add_handler(MessageHandler(new & (filters.Document.ALL | filters.PHOTO), on_other_file))
    app.add_handler(MessageHandler(new & filters.TEXT & ~filters.COMMAND, on_text))
    app.add_handler(CallbackQueryHandler(on_feedback, pattern=r"^fb:"))
    app.add_handler(CallbackQueryHandler(on_noop, pattern=r"^noop$"))
    app.add_error_handler(on_error)
    return app


def run() -> None:
    app = build_app()
    if config.WEBHOOK_URL:
        # Secret derived from the bot token: Telegram sends it back, so random callers can't post fake updates.
        secret = hashlib.sha256(app.bot.token.encode()).hexdigest()[:32]
        log.info("webhook mode on port %s", config.PORT)
        app.run_webhook(
            listen="0.0.0.0", port=config.PORT, url_path="telegram",
            webhook_url=f"{config.WEBHOOK_URL.rstrip('/')}/telegram", secret_token=secret,
            allowed_updates=Update.ALL_TYPES,
        )
    else:
        log.info("polling mode (local)")
        app.run_polling(allowed_updates=Update.ALL_TYPES)


async def digest() -> dict:
    """Morning digest: matches for every active user. A user with no good match gets no message."""
    stats = {"users": 0, "sent": 0, "blocked": 0}
    token = config.require("TELEGRAM_BOT_TOKEN", config.TELEGRAM_BOT_TOKEN)
    async with Bot(token, request=HTTPXRequest(**TIMEOUTS)) as bot:
        for tg_id in await asyncio.to_thread(service.active_users):
            stats["users"] += 1
            try:
                pairs = await asyncio.to_thread(service.find_and_save, tg_id)
                await send_matches(bot, tg_id, pairs)
                stats["sent"] += len(pairs)
            except llm.RateLimited:
                log.warning("digest: rate limited, stopping; remaining users get matches tomorrow")
                break
            except Forbidden:  # user blocked the bot
                stats["blocked"] += 1
                await asyncio.to_thread(service.deactivate, tg_id)
            except Exception:
                log.exception("digest failed for one user")
    log.info("digest: %s", stats)
    return stats
