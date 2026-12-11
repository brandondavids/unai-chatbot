"""Local 4-bit GGUF generator with background loading and post-generation validation."""

from __future__ import annotations

import re
import threading
from pathlib import Path

try:  # package mode
    from .config import (
        ACRONYM_EXPANSIONS,
        DEGREE_MENTION_RE,
        ENTITY_GENERIC_WORDS,
        ENTITY_NOISE_WORDS,
        FACULTY_ALIASES_STRONG,
        FACULTY_MENTION_RE,
        FACULTY_NAMES,
        FORBIDDEN_ENTITIES,
        LEAD_INS,
        LEAD_INS_FOLLOWUP,
        LEAD_INS_MULTI,
        LLM_DISABLED,
        LLM_FILENAME,
        LLM_MAX_TOKENS,
        LLM_N_BATCH,
        LLM_N_CTX,
        LLM_PATH,
        LLM_REPEAT_PENALTY,
        LLM_REPO_ID,
        LLM_SMALLTALK_TOKENS,
        LLM_TEMPERATURE,
        LLM_THREADS,
        LLM_TOP_P,
        MAX_REPLY_CHARS,
        FACULTY_NAMES_EN,
        FACULTY_EN_EXTRA,
        NON_UNAI_PROGRAM_HEADS,
        PROGRAM_MENTION_RE,
        FACULTY_MENTION_TRAILING_RE,
        PROGRAM_ALIASES,
        UNAI_PROGRAMS,
        ENGLISH_MARKERS,
        INDONESIAN_MARKERS,
        SMALLTALK_KEYWORDS,
    )
    from .textutils import normalize
except ImportError:  # script mode
    from config import (
        ACRONYM_EXPANSIONS,
        DEGREE_MENTION_RE,
        ENTITY_GENERIC_WORDS,
        ENTITY_NOISE_WORDS,
        FACULTY_ALIASES_STRONG,
        FACULTY_MENTION_RE,
        FACULTY_NAMES,
        FORBIDDEN_ENTITIES,
        LEAD_INS,
        LEAD_INS_FOLLOWUP,
        LEAD_INS_MULTI,
        LLM_DISABLED,
        LLM_FILENAME,
        LLM_MAX_TOKENS,
        LLM_N_BATCH,
        LLM_N_CTX,
        LLM_PATH,
        LLM_REPEAT_PENALTY,
        LLM_REPO_ID,
        LLM_SMALLTALK_TOKENS,
        LLM_TEMPERATURE,
        LLM_THREADS,
        LLM_TOP_P,
        MAX_REPLY_CHARS,
        FACULTY_NAMES_EN,
        FACULTY_EN_EXTRA,
        NON_UNAI_PROGRAM_HEADS,
        PROGRAM_MENTION_RE,
        FACULTY_MENTION_TRAILING_RE,
        PROGRAM_ALIASES,
        UNAI_PROGRAMS,
        ENGLISH_MARKERS,
        INDONESIAN_MARKERS,
        SMALLTALK_KEYWORDS,
    )
    from textutils import normalize

NUMBER_RE = re.compile(r"\d[\d.,]*")
# strip list markers ("1.", "2)", "-") before number grounding so numbering is not treated as factual numbers
LIST_MARKER_RE = re.compile(r"(?m)^\s*(?:\d{1,2}[.)]|[-*•])\s+")
URL_RE = re.compile(r"https?://[^\s<>()]+")
TEMPLATE_LEAK_RE = re.compile(r"(<\|im_|</s>|\[/INST\]|<<SYS>>|KONTEKS:)", re.IGNORECASE)
BAD_START_RE = re.compile(r"^(jawaban|answer|asisten|assistant)\s*:\s*", re.IGNORECASE)
# match model-written acronym expansions (including quoted forms) to catch guessed definitions
_EXPANSION_LEAD = r"[\s\"'“”‘’«»`(\[]*"
_EXPANSION_BODY = r"([A-Z][^.;:!?\n]{7,120})"

ACRONYM_EXPANSION_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,9})\s*\(\s*([^()]{8,120}?)\s*\)")
EXPANSION_ACRONYM_RE = re.compile(
    r"((?:[A-Z][\w&-]*\s+){2,7})\s*\(\s*([A-Z][A-Z0-9]{1,9})\s*\)"
)
EXPANSION_SENTENCE_RE = re.compile(
    r"\b([A-Z][A-Z0-9]{1,9})\s+(?i:adalah|merupakan|ialah)\s+"
    r"(?i:singkatan|kepanjangan)\s+(?i:dari|bagi|untuk)?\s*"
    + _EXPANSION_LEAD + _EXPANSION_BODY
)
EXPANSION_REVERSE_RE = re.compile(
    r"\b(?i:singkatan|kepanjangan)\s+(?i:dari\s+)?([A-Z][A-Z0-9]{1,9})\s+"
    r"(?i:adalah|merupakan|ialah)\s*" + _EXPANSION_LEAD + _EXPANSION_BODY
)
RISKY_PHRASES = [
    "atau sebaliknya", "sebaliknya", "biasanya", "umumnya", "kemungkinan",
    "diperkirakan", "kira kira", "lebih dari", "kurang lebih",
    "dan sebagainya", "dan lain lain",
]


def _contains_phrase(norm_text: str, phrase: str) -> bool:
    return f" {phrase} " in f" {norm_text} "


def _canonical_number(value: str) -> str:
    return re.sub(r"[.,]", "", value).lstrip("0") or "0"


def _numbers_offender(reply: str, source: str) -> str | None:
    """return the first number in reply absent from source, or none"""
    allowed = {_canonical_number(n) for n in NUMBER_RE.findall(source)}
    body = LIST_MARKER_RE.sub("", reply)
    for number in NUMBER_RE.findall(body):
        if _canonical_number(number) not in allowed:
            return number
    return None


def _numbers_grounded(reply: str, source: str) -> bool:
    return _numbers_offender(reply, source) is None


def _urls_offender(reply: str, source: str) -> str | None:
    """return the first url in reply absent from source, or none"""
    source_norm = source.rstrip("/")
    for url in URL_RE.findall(reply):
        cleaned = url.rstrip(".,);:")
        if cleaned.rstrip("/") not in source_norm:
            return cleaned
    return None


def _urls_grounded(reply: str, source: str) -> bool:
    return _urls_offender(reply, source) is None


def _abbreviation(text: str) -> bool:
    return bool(re.fullmatch(r"[A-Z][A-Z0-9]{1,9}", text))


# official names allowed in expansions even when omitted from the retrieved context
KNOWN_EXPANSION_NAMES = {normalize(name) for name in (
    "Universitas Advent Indonesia",
    *FACULTY_NAMES.values(),
    *FACULTY_NAMES_EN.values(),
    *ACRONYM_EXPANSIONS.values(),
    *(alias for aliases in FACULTY_ALIASES_STRONG.values() for alias in aliases),
)}

_EXPANSION_GLUE = {"dan", "atau", "and", "or", "of", "the", "di", "ke", "serta",
                   "untuk", "for", "pada", "dalam"}


def _looks_like_expansion(acronym: str, expansion: str) -> bool:
    """return true if a parenthetical looks like an acronym expansion rather than a side note"""
    words = [w for w in normalize(expansion).split() if w not in _EXPANSION_GLUE]
    if len(words) < 2:
        return False
    letters = re.sub(r"[^A-Z]", "", acronym.upper())
    return bool(letters) and words[0][:1] == letters[0].lower()


def _expansion_offender(text: str, source: str) -> str | None:
    """return the first ungrounded acronym expansion, or none"""
    pairs = [(m.group(1), m.group(2)) for m in ACRONYM_EXPANSION_RE.finditer(text)]
    pairs += [(m.group(2), m.group(1).strip()) for m in EXPANSION_ACRONYM_RE.finditer(text)]
    pairs += EXPANSION_SENTENCE_RE.findall(text)
    pairs += EXPANSION_REVERSE_RE.findall(text)
    source_norm = normalize(source)
    for acronym, expansion in pairs:
        if not _abbreviation(acronym):
            continue
        exp_norm = normalize(expansion)
        official = ACRONYM_EXPANSIONS.get(acronym)
        if official:
            official_norm = normalize(official)
            if exp_norm and (exp_norm in official_norm or official_norm in exp_norm):
                continue
            if contains_text(source_norm, exp_norm):
                continue
            return f"{acronym} ({expansion.strip()})"
        if not _looks_like_expansion(acronym, expansion):
            continue
        if exp_norm in KNOWN_EXPANSION_NAMES or contains_text(source_norm, exp_norm):
            continue
        return f"{acronym} ({expansion.strip()})"
    return None


def _expansion_grounded(text: str, source: str) -> bool:
    return _expansion_offender(text, source) is None


def _looks_indonesian(text: str) -> bool:
    words = normalize(text).split()
    if not words:
        return False
    id_hits = sum(1 for w in words if w in INDONESIAN_MARKERS)
    en_hits = sum(1 for w in words if w in ENGLISH_MARKERS)
    return en_hits <= id_hits + 1


def detect_language(text: str) -> str:
    """detect query language ('en' or default 'id') from word markers"""
    words = normalize(text).split()
    id_hits = sum(1 for w in words if w in INDONESIAN_MARKERS)
    en_hits = sum(1 for w in words if w in ENGLISH_MARKERS)
    return "en" if en_hits > id_hits else "id"


def _matches_language(text: str, lang: str) -> bool:
    if lang == "en":
        words = normalize(text).split()
        if not words:
            return False
        id_hits = sum(1 for w in words if w in INDONESIAN_MARKERS)
        en_hits = sum(1 for w in words if w in ENGLISH_MARKERS)
        # require at least one english marker and reject replies dominated by indonesian words
        return en_hits >= 1 and id_hits <= en_hits
    return _looks_indonesian(text)


TRIGGER_WORD_RE = re.compile(
    r"\b(?:fakultas|program\s+studi|prodi|jurusan|program)\b", re.IGNORECASE
)


def _trim_noise(phrase: str) -> str:
    """strip boundary connector words so 'ekonomi unai' normalizes to 'ekonomi'"""
    words = normalize(phrase).split()
    while words and words[-1] in ENTITY_NOISE_WORDS:
        words.pop()
    while words and words[0] in ENTITY_NOISE_WORDS:
        words.pop(0)
    return " ".join(words)


def contains_text(norm_text: str, phrase: str) -> bool:
    return f" {normalize(phrase)} " in f" {norm_text} "


def _faculty_suffixes() -> set[str]:
    suffixes = set()
    for name in FACULTY_NAMES.values():
        suffixes.add(normalize(name).removeprefix("fakultas ").strip())
    # include english faculty names so "faculty of economics" passes alongside indonesian forms
    for name in FACULTY_NAMES_EN.values():
        suffixes.add(normalize(name).removeprefix("faculty of ").strip())
    for extra in FACULTY_EN_EXTRA:
        suffixes.add(normalize(extra))
    for aliases in FACULTY_ALIASES_STRONG.values():
        for alias in aliases:
            norm = normalize(alias)
            if norm.startswith("fakultas "):
                suffixes.add(norm.removeprefix("fakultas ").strip())
    return {s for s in suffixes if s}


FACULTY_SUFFIXES = _faculty_suffixes()
PROGRAM_NAMES = {normalize(p) for p in UNAI_PROGRAMS + PROGRAM_ALIASES}


def _split_entities(phrase: str) -> list[str]:
    """split a list of entity names on trigger words like 'fakultas' or 'prodi'"""
    return [c for c in (normalize(chunk) for chunk in TRIGGER_WORD_RE.split(phrase)) if c]


_GLUE_RE = re.compile(r"\b(?:dan|atau|serta)\b")


def _consumes_all(norm_name: str, vocabulary: set[str]) -> bool:
    """return true if removing known vocabulary (longest first) and connectors leaves no unknown words"""
    rest = f" {norm_name} "
    for name in sorted(vocabulary, key=len, reverse=True):
        rest = re.sub(rf"\b{re.escape(name)}\b", " ", rest)
    rest = _GLUE_RE.sub(" ", rest)
    return not any(word not in ENTITY_GENERIC_WORDS for word in rest.split())


def _name_parts(raw: str) -> list[str]:
    """extract normalized entity fragments from a regex match, dropping generic academic terms"""
    parts = [_trim_noise(p) for p in _split_entities(raw)]
    return [p for p in parts if p and p not in ENTITY_GENERIC_WORDS]


def _entities_offender(reply: str, source: str) -> str | None:
    """return the first ungrounded faculty or study program name, or none"""
    reply_norm = normalize(reply)
    source_norm = normalize(source)

    for entity in FORBIDDEN_ENTITIES:
        if contains_text(reply_norm, entity) and not contains_text(source_norm, entity):
            return entity

    # match capitalized non-unai program heads to avoid false positives on lowercase common words
    for head in NON_UNAI_PROGRAM_HEADS:
        if (re.search(rf"\b{head.capitalize()}\b", reply)
                and not re.search(rf"\b{head.capitalize()}\b", source)):
            return head.capitalize()

    for match in FACULTY_MENTION_RE.finditer(reply):
        phrase = _trim_noise(match.group(1))
        if phrase and (phrase in FACULTY_SUFFIXES or contains_text(source_norm, phrase)):
            continue
        # faculty list is closed; reject anything outside faculty_suffixes unless present in source
        parts = _name_parts(match.group(1))
        if parts and all(_consumes_all(p, FACULTY_SUFFIXES) for p in parts):
            continue
        return match.group(1).strip()

    # inverted english order, e.g. "technology information faculty"
    for match in FACULTY_MENTION_TRAILING_RE.finditer(reply):
        phrase = _trim_noise(match.group(1))
        if not phrase:
            continue
        if phrase in FACULTY_SUFFIXES or contains_text(source_norm, phrase):
            continue
        parts = _name_parts(match.group(1))
        if parts and all(_consumes_all(p, FACULTY_SUFFIXES) for p in parts):
            continue
        return match.group(1).strip()

    for match in PROGRAM_MENTION_RE.finditer(reply):
        phrase = _trim_noise(match.group(1))
        # study program list is closed; reject anything outside unai_programs
        parts = _name_parts(match.group(1))
        if not parts:
            continue
        if all(_consumes_all(p, PROGRAM_NAMES) for p in parts):
            continue
        if phrase and phrase in PROGRAM_NAMES:
            continue
        return match.group(1).strip()

    for match in DEGREE_MENTION_RE.finditer(reply):
        phrase = _trim_noise(match.group(1))
        if phrase and (phrase in PROGRAM_NAMES or contains_text(source_norm, phrase)):
            continue
        parts = _name_parts(match.group(1))
        if not parts:
            continue
        if all(_consumes_all(p, PROGRAM_NAMES) or contains_text(source_norm, p)
               for p in parts):
            continue
        return match.group(1).strip()

    return None


def _entities_grounded(reply: str, source: str) -> bool:
    return _entities_offender(reply, source) is None


def clean_reply(text: str) -> str:
    text = text.strip().strip("`").strip()
    text = TEMPLATE_LEAK_RE.sub("", text)
    text = BAD_START_RE.sub("", text)
    text = re.sub(
        r"\s+yang\s+(?:telah\s+)?(?:disebutkan|tertulis|dijelaskan|ada)\s+"
        r"(?:dalam|di|pada)\s+konteks",
        "", text, flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+(?:dalam|di|pada)\s+konteks", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bkonteks\b", "data", text, flags=re.IGNORECASE)
    text = text.replace("—", ",").replace("–", "-")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# strip known opening lead-ins before entity validation so greetings do not trigger entity checks
LEAD_IN_CANDIDATES = LEAD_INS + LEAD_INS_MULTI + LEAD_INS_FOLLOWUP
LEAD_IN_PREFIX_RE = re.compile(
    r"^\s*(?:"
    + "|".join(re.escape(text) for text in sorted(
        (t for t in LEAD_IN_CANDIDATES if t), key=len, reverse=True))
    + r")\s*",
    re.IGNORECASE,
)


def strip_lead_in(text: str) -> str:
    """remove bot lead-ins or short greeting sentences without cutting factual sentences"""
    cleaned = LEAD_IN_PREFIX_RE.sub("", text, count=1).strip()
    if cleaned != text.strip():
        return cleaned

    greeting_starts = ("tentu", "baik", "boleh", "siap", "dengan senang hati",
                       "silakan", "oke", "halo", "hai", "selamat")
    # short fact-free greeting clauses often prepended by the small llm
    greeting_phrases = (
        "saya bisa bantu", "saya siap bantu", "saya bantu", "senang bisa membantu",
        "ada yang bisa saya bantu", "semoga membantu", "saya di sini untuk membantu",
        "saya akan bantu", "mari saya bantu",
    )
    # stop stripping as soon as a sentence is long or mentions a faculty/program
    remaining = text.strip()
    while True:
        match = re.match(r"^([^\n.!?:]{0,80}[.!?:])\s+", remaining)
        if not match:
            return remaining
        opening = normalize(match.group(1))
        if len(opening.split()) > 14:
            return remaining
        if any(name in opening for name in FACULTY_SUFFIXES):
            return remaining
        if any(name in opening for name in PROGRAM_NAMES):
            return remaining
        is_greeting = (
            opening.startswith(greeting_starts)
            or any(phrase in opening for phrase in greeting_phrases)
        )
        if not is_greeting:
            return remaining
        remaining = remaining[match.end():].strip()
        if not remaining:
            return text.strip()


def opening_line(text: str) -> str:
    """return the normalized first sentence to detect repeated openings"""
    first = re.split(r"(?<=[.!?:])\s|\n", text.strip(), maxsplit=1)[0]
    return normalize(first)


def repeats_opening(reply: str, previous: str | None) -> bool:
    """return true if reply opens with the same sentence as the previous turn"""
    if not previous:
        return False
    current = opening_line(reply)
    return bool(current) and current == opening_line(previous)


def validate_reply(reply: str, source: str, smalltalk: bool = False, lang: str = "id") -> bool:
    return reject_reason(reply, source, smalltalk, lang) is None


def reject_reason(reply: str, source: str, smalltalk: bool = False,
                  lang: str = "id") -> str | None:
    """return the first validation failure reason, or none if the reply passes"""
    if not reply or len(reply) < 8:
        return "jawaban kosong atau terlalu pendek"
    # max_reply_chars=0 disables the cap; generation length is already bounded by max_tokens
    if MAX_REPLY_CHARS and len(reply) > MAX_REPLY_CHARS:
        return f"jawaban melewati {MAX_REPLY_CHARS} karakter"
    if TEMPLATE_LEAK_RE.search(reply):
        return "menyisakan token template"
    if "konteks" in normalize(reply) or "context" in normalize(reply):
        return "membocorkan kata konteks"
    if not _matches_language(reply, lang):
        return f"bahasa tidak cocok dengan pertanyaan ({lang})"
    if smalltalk:
        return None
    offender = _numbers_offender(reply, source)
    if offender:
        return f"angka {offender!r} tidak ada di sumber"
    offender = _urls_offender(reply, source)
    if offender:
        return f"tautan {offender!r} tidak ada di sumber"
    offender = _expansion_offender(reply, source)
    if offender:
        return f"kepanjangan {offender!r} tidak ada di sumber"
    body = strip_lead_in(reply)
    offender = _entities_offender(body, source)
    if offender:
        return f"nama {offender!r} tidak ada di sumber"
    norm_reply = normalize(reply)
    norm_source = normalize(source)
    for phrase in RISKY_PHRASES:
        if _contains_phrase(norm_reply, phrase) and not _contains_phrase(norm_source, phrase):
            return f"memakai frasa berisiko: {phrase!r}"
    return None


def validate_smalltalk(reply: str, kind: str, lang: str = "id") -> bool:
    if not reply or len(reply) < 8 or len(reply) > 400:
        return False
    if TEMPLATE_LEAK_RE.search(reply):
        return False
    norm = normalize(reply)
    if "konteks" in norm or "context" in norm:
        return False
    if not _matches_language(reply, lang):
        return False
    keywords = SMALLTALK_KEYWORDS.get(kind, [])
    return any(word in norm for word in keywords)


class AnswerGenerator:
    """thread-safe llama.cpp wrapper with background model loading"""

    def __init__(
        self,
        model_path: Path = LLM_PATH,
        model_name: str = LLM_FILENAME,
        verbose: bool = True,
    ):
        self.model_path = Path(model_path)
        self.model_name = model_name
        self.verbose = verbose
        self._state = "disabled" if LLM_DISABLED else "idle"
        self._error: str | None = None
        self._llm = None
        self._lock = threading.Lock()
        self._load_thread: threading.Thread | None = None

    @property
    def ready(self) -> bool:
        return self._state == "ready"

    @property
    def state(self) -> str:
        return self._state

    @property
    def error(self) -> str | None:
        return self._error

    def status(self) -> dict:
        return {"state": self._state, "model": self.model_name, "error": self._error}

    def start_loading(self) -> None:
        if self._state in {"ready", "disabled"}:
            return
        if self._load_thread and self._load_thread.is_alive():
            return
        self._state = "loading"
        self._load_thread = threading.Thread(target=self._load, name="llm-loader", daemon=True)
        self._load_thread.start()

    def _load(self) -> None:
        try:
            if not self.model_path.exists():
                self._log(f"[..] Model belum ada, mengunduh {LLM_FILENAME} (sekali saja).")
                from huggingface_hub import hf_hub_download

                downloaded = hf_hub_download(
                    repo_id=LLM_REPO_ID,
                    filename=LLM_FILENAME,
                    local_dir=str(self.model_path.parent),
                )
                self.model_path = Path(downloaded)
            from llama_cpp import Llama

            self._log(f"[..] Memuat model generatif: {self.model_name}")
            self._llm = Llama(
                model_path=str(self.model_path),
                n_ctx=LLM_N_CTX,
                n_batch=LLM_N_BATCH,
                n_threads=LLM_THREADS,
                verbose=False,
            )
            self._state = "ready"
            self._error = None
            self._log("[ok] Model generatif siap.")
        except Exception as exc:  # corrupted file, low ram, or llama.cpp backend failure
            self._state = "error"
            self._error = str(exc)
            self._llm = None
            self._log(f"[warn] Gagal memuat model generatif: {exc}. Chat memakai mode ringkas.")

    def _log(self, *args):
        if self.verbose:
            print(*args, flush=True)

    def generate(self, messages: list[dict], max_tokens: int, temperature: float) -> str:
        if not self.ready or self._llm is None:
            return ""
        with self._lock:
            result = self._llm.create_chat_completion(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=LLM_TOP_P,
                repeat_penalty=LLM_REPEAT_PENALTY,
                stop=["<|im_end|>"],
            )
        try:
            return clean_reply(result["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError):
            return ""

    def converse(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=LLM_SMALLTALK_TOKENS,
            temperature=0.5,
        )

    def answer(self, system_prompt: str, user_prompt: str) -> str:
        return self.generate(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=LLM_MAX_TOKENS,
            temperature=LLM_TEMPERATURE,
        )
