"""Chatbot orchestrator: domain guardrails, BERT retrieval, and Qwen generation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

try:  # package mode
    from .config import (
        BOT_NAME,
        DATA_DIR,
        EMBED_MODEL_ID,
        LLM_CONTEXT_CHARS,
        LLM_DISABLED,
        LLM_FILENAME,
        LLM_PATH,
        MSG_GREETING,
        NEWS_SYSTEM_PROMPT,
        SMALLTALK_INSTRUCTIONS,
        SMALLTALK_SYSTEM_PROMPT,
        SYSTEM_PROMPT,
        WEB_SYSTEM_PROMPT,
        msg,
    )
    from .generator import (
        AnswerGenerator,
        detect_language,
        reject_reason,
        repeats_opening,
        strip_lead_in,
        validate_reply,
        validate_smalltalk,
    )
    from .knowledge import KnowledgeBase
    from .retrieval import RetrievalResult, Retriever, SessionState
    from .textutils import expand_slang, normalize
    from .websearch import NewsSearch
except ImportError:  # script mode
    from config import (
        BOT_NAME,
        DATA_DIR,
        EMBED_MODEL_ID,
        LLM_CONTEXT_CHARS,
        LLM_DISABLED,
        LLM_FILENAME,
        LLM_PATH,
        MSG_GREETING,
        NEWS_SYSTEM_PROMPT,
        SMALLTALK_INSTRUCTIONS,
        SMALLTALK_SYSTEM_PROMPT,
        SYSTEM_PROMPT,
        WEB_SYSTEM_PROMPT,
        msg,
    )
    from generator import (
        AnswerGenerator,
        detect_language,
        reject_reason,
        repeats_opening,
        strip_lead_in,
        validate_reply,
        validate_smalltalk,
    )
    from knowledge import KnowledgeBase
    from retrieval import RetrievalResult, Retriever, SessionState
    from textutils import expand_slang, normalize
    from websearch import NewsSearch


@dataclass
class BotReply:
    reply: str
    type: str                      # answer | multi | not_found | reject | smalltalk | empty
    score: float = 0.0
    sources: list[str] = field(default_factory=list)
    mode: str = "ringkas"          # "ai" = generative model, "ringkas" = extractive fallback
    model: str | None = None

    def to_dict(self) -> dict:
        return {
            "reply": self.reply,
            "type": self.type,
            "score": round(float(self.score), 4),
            "sources": self.sources,
            "mode": self.mode,
            "model": self.model,
        }


# app prepends first-turn greetings so the small llm does not reply with a greeting alone
GREETING_OPEN_RE = re.compile(
    r"^(halo+|hallo+|helo+|hai+|hi+|hello+|hey+|hei+|selamat (pagi|siang|sore|malam)|"
    r"shalom|assalamualaikum|good (morning|afternoon|evening))\b",
    re.IGNORECASE,
)


def ensure_greeting(text: str, lang: str = "id") -> str:
    """prepend a short greeting unless the reply already opens with one"""
    greeting = "Hello!" if lang == "en" else "Halo!"
    return text if GREETING_OPEN_RE.match(text) else f"{greeting} {text}"


def language_line(lang: str) -> str:
    """explicit language directive placed at the start of the llm prompt"""
    return "Jawab dalam Bahasa Inggris." if lang == "en" else "Jawab dalam Bahasa Indonesia."


class UNAIChatbot:
    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        model_id: str = EMBED_MODEL_ID,
        llm_path: Path = LLM_PATH,
        verbose: bool = True,
        load_model: bool = True,
    ):
        self.verbose = verbose
        self._log("[..] Membaca data dari folder:", data_dir)
        self.kb = KnowledgeBase(Path(data_dir))
        self._log(f"[data] {len(self.kb.entries)} potongan pengetahuan dimuat dari {len(self.kb.files)} berkas.")

        self.retriever = Retriever(self.kb, model_id=model_id, verbose=verbose)
        self.news = NewsSearch(verbose=verbose)
        self.generator = AnswerGenerator(model_path=Path(llm_path), verbose=verbose)
        if load_model and not LLM_DISABLED:
            self.generator.start_loading()
        self._log("[ok] Chatbot UNAI siap.")

    def _log(self, *args):
        if self.verbose:
            print(*args, flush=True)

    @property
    def generator_ready(self) -> bool:
        return self.generator.ready

    def status(self) -> dict:
        return {
            "status": "ok",
            "greeting": MSG_GREETING,
            "entries": len(self.kb.entries),
            "files": self.kb.files,
            "generator": self.generator.status(),
        }

    def ask(self, message: str, session_id: str | None = None) -> BotReply:
        text = (message or "").strip()[:500]
        state = self.retriever.session(session_id)
        if not normalize(text):
            return BotReply(msg("empty"), "empty")

        text = expand_slang(text)
        lang = detect_language(text)
        kind = self.retriever.small_talk_kind(text)
        if kind:
            return self._small_talk(text, kind, lang)

        if self.retriever.mentions_other_university(text):
            return BotReply(msg("reject", lang), "reject")

        # check non-unai programs before non-campus topics so queries like "pariwisata" return not_found, not reject
        if self.retriever.mentions_non_unai_program(text):
            return BotReply(msg("not_found", lang), "not_found")

        if self.retriever.mentions_non_campus_topic(text):
            return BotReply(msg("reject", lang), "reject")

        if self.news.is_news_query(text):
            return self._answer_news(text, lang)

        text = self.retriever.strip_greeting(text)
        result = self.retriever.retrieve(text, state)

        if result.status == "reject":
            return BotReply(msg("reject", lang), "reject", result.score)
        if result.status == "not_found":
            web_reply = self._answer_web(text, lang)
            if web_reply:
                return web_reply
            return BotReply(msg("not_found", lang), "not_found", result.score)

        return self._answer_from_entries(text, result, state, lang)

    def _small_talk(self, text: str, kind: str, lang: str = "id") -> BotReply:
        canned = self.retriever.small_talk_fallback(kind, lang)
        if self.generator.ready:
            instruction = SMALLTALK_INSTRUCTIONS.get(kind, SMALLTALK_INSTRUCTIONS["greeting"])
            if lang == "en":
                instruction = f"{instruction} Balas dalam Bahasa Inggris."
            prompt = f"Pesan pengguna: {text}\n{instruction}"
            reply = self.generator.converse(SMALLTALK_SYSTEM_PROMPT, prompt)
            if validate_smalltalk(reply, kind, lang):
                return BotReply(reply, "smalltalk", 1.0, mode="ai", model=self.generator.model_name)
        return BotReply(canned, "smalltalk", 1.0)

    def _answer_news(self, question: str, lang: str = "id") -> BotReply:
        items = self.news.search(question)
        if not items:
            return BotReply(msg("news_unavailable", lang), "not_found")
        sources = self.news.sources(items)
        extractive = self.news.render_text(items)

        if not self.generator.ready:
            return BotReply(extractive, "news", 1.0, sources)

        context = self.news.render_context(items, LLM_CONTEXT_CHARS)
        if not context:
            return BotReply(extractive, "news", 1.0, sources)

        prompt = (
            f"{language_line(lang)}\n"
            "DAFTAR BERITA TERBARU UNAI:\n"
            f"{context}\n\n"
            "PERTANYAAN PENGGUNA:\n"
            f"{question}\n\n"
            "Rangkum berita terbaru yang paling relevan dengan pertanyaan pengguna. "
            "Sebutkan tanggal terbit bila tersedia dan sertakan tautan berita dari daftar. "
            "Maksimal empat kalimat. Jangan menambah fakta baru."
        )
        reply = self.generator.answer(NEWS_SYSTEM_PROMPT, prompt)

        source = f"{context}\n{question}"
        if validate_reply(reply, source, lang=lang):
            if not any(item.link and item.link in reply for item in items):
                reply = f"{reply}\nSelengkapnya: {items[0].link}"
            return BotReply(reply, "news", 1.0, sources,
                            mode="ai", model=self.generator.model_name)
        if self.verbose and reply:
            self._log(f"[warn] Jawaban berita tidak lolos validasi; memakai mode ringkas. "
                      f"Alasan: {reject_reason(reply, source, lang=lang)}")
        return BotReply(extractive, "news", 1.0, sources)

    def _answer_web(self, question: str, lang: str = "id") -> BotReply | None:
        items = self.news.search_web(question)
        if not items:
            return None
        sources = self.news.sources(items)
        extractive = self.news.render_web_text(items)

        if not self.generator.ready:
            return BotReply(extractive, "web", 1.0, sources)

        context = self.news.render_web_context(items, LLM_CONTEXT_CHARS)
        if not context:
            return BotReply(extractive, "web", 1.0, sources)

        prompt = (
            f"{language_line(lang)}\n"
            "INFORMASI DARI SITUS RESMI UNAI:\n"
            f"{context}\n\n"
            "PERTANYAAN PENGGUNA:\n"
            f"{question}\n\n"
            "Jawab langsung memakai fakta di daftar informasi. "
            "Sebutkan bahwa informasi berasal dari situs resmi UNAI. "
            "Maksimal empat kalimat. Jangan menambah fakta baru."
        )
        reply = self.generator.answer(WEB_SYSTEM_PROMPT, prompt)

        source = f"{context}\n{question}"
        if validate_reply(reply, source, lang=lang):
            if not any(item.link and item.link in reply for item in items):
                reply = f"{reply}\nSelengkapnya: {items[0].link}"
            return BotReply(reply, "web", 1.0, sources,
                            mode="ai", model=self.generator.model_name)
        if self.verbose and reply:
            self._log(f"[warn] Jawaban web tidak lolos validasi; memakai mode ringkas. "
                      f"Alasan: {reject_reason(reply, source, lang=lang)}")
        return BotReply(extractive, "web", 1.0, sources)

    def _answer_from_entries(self, question: str, result: RetrievalResult,
                             state: SessionState, lang: str = "id") -> BotReply:
        entries = result.entries
        kind = "multi" if len(entries) > 1 else "answer"
        followup = state.answered > 0

        def fallback() -> BotReply:
            # build lazily so lead-in state does not advance when the llm succeeds
            text = self.retriever.render_extractive(entries, state)
            if not followup:
                text = ensure_greeting(text, lang)
            return BotReply(text, kind, result.score, result.sources)

        # single-row worship events are already exact; bypass the small llm to avoid greeting-only failures
        if self.retriever._worship_event_indices(question):
            return fallback()

        if not self.generator.ready:
            return fallback()

        context = self.retriever.render_context(entries, LLM_CONTEXT_CHARS)
        if not context:
            return fallback()

        turn = ("Ini pertanyaan lanjutan dalam percakapan yang sama. "
                "Jangan ulangi sapaan pembuka, langsung jawab."
                if followup else
                "Ini pesan pertama pengguna dalam percakapan ini. "
                "Jawab langsung pertanyaannya; jangan membalas dengan sapaan saja.")
        prompt = (
            f"{language_line(lang)}\n"
            f"{turn}\n\n"
            "KONTEKS:\n"
            f"{context}\n\n"
            "PERTANYAAN PENGGUNA:\n"
            f"{question}\n\n"
            "Jawab dengan ramah seperti staf layanan kampus. Bila isinya daftar, rincian, "
            "atau langkah, tulis sebagai poin dengan tanda hubung (- ) di awal baris. "
            "Sebut hanya fakta yang ada di KONTEKS. Jangan menambah fakta baru."
        )
        reply = self.generator.answer(SYSTEM_PROMPT, prompt)

        # strip repeated opening phrases on follow-up turns
        if followup and repeats_opening(reply, state.last_opening):
            reply = strip_lead_in(reply)

        source = f"{context}\n{question}"
        if validate_reply(reply, source, lang=lang):
            if not followup:
                reply = ensure_greeting(reply, lang)
            state.answered += 1
            state.last_opening = reply
            return BotReply(reply, kind, result.score, result.sources,
                            mode="ai", model=self.generator.model_name)
        if self.verbose and reply:
            self._log(f"[warn] Jawaban model tidak lolos validasi; memakai mode ringkas. "
                      f"Alasan: {reject_reason(reply, source, lang=lang)}")
        return fallback()


__all__ = ["BotReply", "SessionState", "UNAIChatbot"]
