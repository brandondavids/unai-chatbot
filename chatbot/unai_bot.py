"""Terminal CLI for UNAI Chatbot."""

from __future__ import annotations

try:  # package mode (python -m chatbot.unai_bot)
    from .config import BOT_NAME, MSG_BYE, MSG_GREETING
    from .engine import UNAIChatbot
except ImportError:  # script mode (python chatbot/unai_bot.py)
    from config import BOT_NAME, MSG_BYE, MSG_GREETING
    from engine import UNAIChatbot

__all__ = ["BOT_NAME", "MSG_GREETING", "UNAIChatbot", "main"]


def plain(text: str) -> str:
    """strip bold markers for terminal output while keeping bullet lines"""
    return text.replace("**", "").strip()


def main() -> None:
    bot = UNAIChatbot()
    print(f"\n{BOT_NAME}: Siap! Ketik 'exit' untuk keluar.\n")
    while True:
        try:
            user_input = input("Anda: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "keluar"}:
            print(f"{BOT_NAME}: {MSG_BYE}")
            break
        reply = bot.ask(user_input, session_id="cli")
        print(f"\n{BOT_NAME}: {plain(reply.reply)}\n")


if __name__ == "__main__":
    main()
