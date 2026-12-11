"""Semantic retrieval (BERT), hybrid ranking, and campus domain guardrails."""

from __future__ import annotations

import difflib
import hashlib
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

try:  # package mode
    from .config import (
        ACRONYM_EXPANSIONS,
        AMBIGUITY_MARGIN,
        ANSWER_THRESHOLD,
        ATTR_MISS_PENALTY,
        ATTR_OTHER_BOOST,
        ATTR_ROW_BOOST,
        CACHE_DIR,
        CONTACT_FAQ_BOOST,
        EMBED_MODEL_ID,
        ENTITY_WORDS,
        FACULTY_ALIASES_STRONG,
        FACULTY_ALIASES_WEAK,
        FACULTY_BOOST,
        FACULTY_MISMATCH,
        FACULTY_NAMES,
        GENERAL_PENALTY,
        GREETING_RE,
        HISTORY_PENALTY,
        LEXICAL_WEIGHT,
        LEADER_ROLE_BOOST,
        LEADER_ROLE_PENALTY,
        LIST_BOOST,
        MAX_SEQ_LEN,
        MSG,
        MSG_UNAVAILABLE_PREFIX,
        msg,
        LEAD_INS,
        LEAD_INS_FOLLOWUP,
        LEAD_INS_MULTI,
        NON_CAMPUS_TOPICS,
        NON_UNAI_PROGRAM_PHRASES,
        NON_UNAI_PROGRAMS,
        OTHER_UNIVERSITIES,
        OTHER_UNIVERSITIES_UPPER,
        OUT_OF_DOMAIN_EXAMPLES,
        PMB_WEBSITE,
        POINTER_ANSWER_PENALTY,
        PROGRAM_BOOST,
        SMALL_TALK,
        STOPWORDS,
        STRONG_KEYWORDS,
        SYNONYMS,
        UNAI_WEBSITE,
        UNIVERSITY_ATTR_BOOST,
        UNIVERSITY_BOOST,
        UNIVERSITY_FACULTY_PENALTY,
        UNIVERSITY_LEVEL_WORDS,
        UNIVERSITY_LEADERS,
        WEAK_KEYWORDS,
        WEAK_THRESHOLD,
    )
    from .knowledge import Entry, KnowledgeBase
    from .textutils import (
        contains_phrase,
        detect_faculties,
        expand_acronyms,
        expand_slang,
        normalize,
        normalize_bullets,
        to_bullets,
        token_variants,
    )
except ImportError:  # script mode
    from config import (
        ACRONYM_EXPANSIONS,
        AMBIGUITY_MARGIN,
        ANSWER_THRESHOLD,
        ATTR_MISS_PENALTY,
        ATTR_OTHER_BOOST,
        ATTR_ROW_BOOST,
        CACHE_DIR,
        CONTACT_FAQ_BOOST,
        EMBED_MODEL_ID,
        ENTITY_WORDS,
        FACULTY_ALIASES_STRONG,
        FACULTY_ALIASES_WEAK,
        FACULTY_BOOST,
        FACULTY_MISMATCH,
        FACULTY_NAMES,
        GENERAL_PENALTY,
        GREETING_RE,
        HISTORY_PENALTY,
        LEXICAL_WEIGHT,
        LEADER_ROLE_BOOST,
        LEADER_ROLE_PENALTY,
        LIST_BOOST,
        MAX_SEQ_LEN,
        MSG,
        MSG_UNAVAILABLE_PREFIX,
        msg,
        LEAD_INS,
        LEAD_INS_FOLLOWUP,
        LEAD_INS_MULTI,
        NON_CAMPUS_TOPICS,
        NON_UNAI_PROGRAM_PHRASES,
        NON_UNAI_PROGRAMS,
        OTHER_UNIVERSITIES,
        OTHER_UNIVERSITIES_UPPER,
        OUT_OF_DOMAIN_EXAMPLES,
        PMB_WEBSITE,
        POINTER_ANSWER_PENALTY,
        PROGRAM_BOOST,
        SMALL_TALK,
        STOPWORDS,
        STRONG_KEYWORDS,
        SYNONYMS,
        UNAI_WEBSITE,
        UNIVERSITY_ATTR_BOOST,
        UNIVERSITY_BOOST,
        UNIVERSITY_FACULTY_PENALTY,
        UNIVERSITY_LEVEL_WORDS,
        UNIVERSITY_LEADERS,
        WEAK_KEYWORDS,
        WEAK_THRESHOLD,
    )
    from knowledge import Entry, KnowledgeBase
    from textutils import (
        contains_phrase,
        detect_faculties,
        expand_acronyms,
        expand_slang,
        normalize,
        normalize_bullets,
        to_bullets,
        token_variants,
    )


PROGRAM_ALIASES = {
    "akuntansi": ["akuntansi"],
    "manajemen": ["manajemen"],
    "bisnis digital": ["bisnis digital"],
    "magister manajemen": ["magister manajemen"],
    "ilmu filsafat": ["ilmu filsafat", "filsafat", "teologi"],
    "teknik informatika": ["teknik informatika", "informatika"],
    "sistem informasi": ["sistem informasi"],
    "pendidikan matematika": ["pendidikan matematika"],
    "pendidikan bahasa inggris": ["pendidikan bahasa inggris", "pendidikan bahasa"],
    "biologi": ["biologi"],
    "farmasi": ["farmasi"],
    "keperawatan": ["keperawatan", "keperawat"],
    "profesi ners": ["profesi ners", "ners"],
    "magister keperawatan": ["magister keperawatan"],
}

CONTACT_QUERY_RE = re.compile(
    r"\b(kontak|hubungi|menghubungi|telepon|telp|nomor|alamat|email)\b",
    re.IGNORECASE,
)

# penalize answers that only point to another section (e.g. "ada di bagian 2")
POINTER_ANSWER_RE = re.compile(
    r"\b(?:ada|terdapat|tercantum|tersedia|tertera|dijelaskan|dirinci)\s+"
    r"(?:di|pada)\s+(?:bagian|dokumen|tabel|halaman)\b",
    re.IGNORECASE,
)

LIST_QUERY_RE = re.compile(
    r"(jurusan|program studi|prodi|program|programs|majors|major|courses)"
    r".{0,40}(apa saja|apa aja|daftar|list|apa|available|what)"
    r"|(apa saja|apa aja|daftar|list|what|which).{0,40}"
    r"(jurusan|program studi|prodi|program|programs|majors|major|courses)",
    re.IGNORECASE,
)

# broad worship queries return full schedules; explicit events/days return a single row
WORSHIP_SCHEDULE_RE = re.compile(r"\b(?:worship|ibadah|kebaktian)\b", re.IGNORECASE)
WORSHIP_EVENT_RE = re.compile(
    r"\b(?:pagi|sore|malam|senin|selasa|rabu|kamis|jumat|jum'at|sabtu|minggu|"
    r"sabat|sabbath|vesper|phd|pa|pemuda\s+advent)\b",
    re.IGNORECASE,
)

ATTR_TRIGGERS = {
    "akreditasi": ["akreditasi", "terakreditasi", "accreditation", "accredited"],
    "dekan": ["dekan", "dean"],
    "rektor": ["rektor", "rector"],
    "biaya": ["biaya", "ukt", "spp", "tuition", "fee", "fees", "cost"],
    "sks": ["sks", "kredit"],
    "lama studi": ["lama studi", "lama kuliah", "berapa semester", "berapa tahun"],
    "kurikulum": ["kurikulum", "mata kuliah", "curriculum"],
    "peminatan": ["peminatan", "konsentrasi", "bidang keahlian"],
    "prospek": ["prospek", "karier", "career", "bekerja", "kerja"],
    "visi": ["visi", "vision"],
    "misi": ["misi", "mission"],
    "tujuan": ["tujuan"],
    "sejarah": ["sejarah", "berdiri", "didirikan", "history"],
    "alamat": ["alamat", "lokasi", "address", "location", "located", "where"],
    "telepon": ["telepon", "telp", "nomor", "phone", "kontak", "hubungi", "menghubungi",
                "contact"],
    "email": ["email", "surel"],
    "website": ["website", "situs"],
    "beasiswa": ["beasiswa", "scholarship", "keringanan"],
    "fasilitas": ["fasilitas", "laboratorium", "asrama", "gedung", "kafetaria",
                  "kantin", "perpustakaan", "kapel", "klinik", "facility",
                  "facilities", "dormitory", "dorm", "library", "cafeteria"],
    "jurnal": ["jurnal", "journal", "publikasi"],
    "pendaftaran": ["pendaftaran", "mendaftar", "alur", "syarat", "persyaratan",
                    "dokumen", "berkas", "apply", "application", "admission"],
}


@dataclass
class SessionState:
    last_faculty: str | None = None
    last_in_domain: bool = False
    # track answered count and prior openings to rotate lead-ins and avoid repeats
    answered: int = 0
    last_lead_in: str | None = None
    last_opening: str | None = None


@dataclass
class RetrievalResult:
    status: str                        # "ok" | "reject" | "not_found"
    entries: list[Entry] = field(default_factory=list)
    score: float = 0.0
    sources: list[str] = field(default_factory=list)
    level: str = "none"
    query: str = ""
    used_context: bool = False


class BertEncoder:
    """compute l2-normalized mean-pooled bert sentence embeddings"""

    def __init__(self, model_id: str = EMBED_MODEL_ID):
        self.model_id = model_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self._lock = threading.Lock()

    @torch.inference_mode()
    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        vectors = []
        with self._lock:
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                enc = self.tokenizer(batch, padding=True, truncation=True,
                                     max_length=MAX_SEQ_LEN, return_tensors="pt").to(self.device)
                out = self.model(**enc).last_hidden_state
                mask = enc["attention_mask"].unsqueeze(-1).to(out.dtype)
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
                vectors.append(pooled.cpu().numpy().astype(np.float32))
        return np.vstack(vectors) if vectors else np.zeros((0, 1), dtype=np.float32)


class Retriever:
    def __init__(self, kb: KnowledgeBase, model_id: str = EMBED_MODEL_ID, verbose: bool = True):
        self.kb = kb
        self.verbose = verbose
        self._log(f"[..] Memuat model pencarian: {model_id}")
        self.encoder = BertEncoder(model_id)

        self.key_texts: list[str] = []
        self.key_owner: list[int] = []
        for idx, entry in enumerate(kb.entries):
            for key in entry.keys:
                self.key_texts.append(key)
                self.key_owner.append(idx)
        self.key_owner_arr = np.array(self.key_owner)
        self.key_tokens = [self._content_tokens(k) for k in self.key_texts]
        self.key_names_faculty = np.array(
            [bool(detect_faculties(k.split("\n")[0], include_weak=False)) for k in self.key_texts])
        self.key_vectors = self._load_or_encode(self.key_texts, model_id, "kb")
        self.key_vectors_exp = self._load_or_encode(
            [expand_acronyms(k) for k in self.key_texts], model_id, "kbx")
        self.ood_vectors = self._load_or_encode(OUT_OF_DOMAIN_EXAMPLES, model_id, "ood")
        self.entry_faculty = [e.faculty for e in self.kb.entries]
        self.entry_program_blob = [
            normalize(e.heading + " " + (e.keys[0] if e.keys else "")) for e in self.kb.entries
        ]
        self.entry_programs = [
            {program for program, aliases in PROGRAM_ALIASES.items()
             if any(contains_phrase(blob, alias) for alias in aliases)}
            for blob in self.entry_program_blob
        ]
        # ranking attribute flags use heading + first key; availability uses full entry text
        self.entry_attr_flags: list[set[str]] = []
        self.entry_attr_all: list[set[str]] = []
        self.entry_attr_headline: list[set[str]] = []
        self.general_attrs: set[str] = set()
        self.general_headline_attrs: set[str] = set()
        self.faculty_attrs: dict[str, set[str]] = {}
        for entry, blob in zip(self.kb.entries, self.entry_program_blob):
            if entry.faculty is None:
                blob = f"{blob} {normalize(entry.answer + ' ' + ' '.join(entry.keys[1:]))}"
            self.entry_attr_flags.append({
                attr for attr, triggers in ATTR_TRIGGERS.items()
                if any(contains_phrase(blob, trigger) for trigger in triggers)
            })
            headline = self.entry_program_blob[len(self.entry_attr_headline)]
            for key in entry.keys[1:]:
                if key.lower().startswith(
                        ("alamat", "lokasi", "telepon", "email", "website", "kontak")):
                    headline = f"{headline} {normalize(key)}"
            headline_attrs = {
                attr for attr, triggers in ATTR_TRIGGERS.items()
                if any(contains_phrase(headline, trigger) for trigger in triggers)
            }
            self.entry_attr_headline.append(headline_attrs)
            if entry.faculty is None:
                self.general_headline_attrs |= headline_attrs
            full = normalize(f"{entry.heading} {entry.answer} {' '.join(entry.keys)}")
            attrs = {
                attr for attr, triggers in ATTR_TRIGGERS.items()
                if any(contains_phrase(full, trigger) for trigger in triggers)
            }
            self.entry_attr_all.append(attrs)
            if entry.faculty is None:
                self.general_attrs |= attrs
            else:
                self.faculty_attrs.setdefault(entry.faculty, set()).update(attrs)

        self._build_keyword_sets()
        self.sessions: OrderedDict[str, SessionState] = OrderedDict()
        self._sessions_lock = threading.Lock()

    def _log(self, *args):
        if self.verbose:
            print(*args, flush=True)

    def _load_or_encode(self, texts: list[str], model_id: str, tag: str) -> np.ndarray:
        digest = hashlib.sha256(("\x1f".join([model_id] + texts)).encode("utf-8")).hexdigest()[:16]
        path = CACHE_DIR / f"{tag}_{digest}.npy"
        if path.exists():
            try:
                arr = np.load(path)
                if arr.shape[0] == len(texts):
                    return arr
            except Exception:
                pass
        arr = self.encoder.encode(texts)
        try:
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            for old in CACHE_DIR.glob(f"{tag}_*.npy"):
                old.unlink(missing_ok=True)
            np.save(path, arr)
        except OSError:
            pass
        return arr

    def _build_keyword_sets(self):
        strong = set(STRONG_KEYWORDS)
        for aliases in FACULTY_ALIASES_STRONG.values():
            strong.update(aliases)
        # include leader aliases (e.g. pr1, wr3) explicitly since acronym scanning skips digits
        for leader in UNIVERSITY_LEADERS:
            strong.update(leader["aliases"])
        weak = set(WEAK_KEYWORDS)
        for aliases in FACULTY_ALIASES_WEAK.values():
            weak.update(aliases)

        # harvest uppercase acronyms (e.g. laminfokom, ospek) and officials' names from the corpus
        corpus = "\n".join(e.answer + "\n" + "\n".join(e.keys) for e in self.kb.entries)
        for acr in re.findall(r"\b[A-Z][A-Z\-]{2,}\b", corpus):
            acr = normalize(acr)
            if acr and acr not in STOPWORDS and len(acr) >= 3:
                strong.add(acr)
        title_words = {"dr", "pdt", "prof", "st", "mt", "se", "mm", "ma", "mag", "phd",
                       "sth", "sag", "mfil", "mba", "bsac", "cpa", "australia", "tesl",
                       "mar", "si", "ssi", "ph", "ir"}
        role_re = re.compile(
            r"(dekan|ketua(?: umum| program studi[^:|]*| prodi)?|rektor|wakil rektor[^:|]*|"
            r"sekretaris umum|bendahara umum)\s*[:|]\s*([^\n]+)", re.IGNORECASE)
        for _, name in role_re.findall(corpus):
            name = re.split(r",| \(", name)[0]
            for tok in normalize(name).split():
                if len(tok) >= 4 and tok not in title_words:
                    strong.add(tok)
        for match in re.findall(r"(?:Dekan [^:]*?adalah|Dekan pertama[^:]*:)\s*([^,.]+)", corpus):
            for tok in normalize(match).split():
                if len(tok) >= 4 and tok not in title_words:
                    strong.add(tok)
        self.strong_keywords = strong
        self.weak_keywords = weak - strong
        self.single_word_keywords = {k for k in strong | weak if " " not in k}
        self.corpus_tokens = set(normalize(corpus).split())

    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        """extract non-stopword content tokens with root variants and synonyms"""
        cleaned = re.sub(r"^visi,\s*misi,\s*dan\s*tujuan\s+", "", text, flags=re.IGNORECASE)
        tokens: set[str] = set()
        for tok in normalize(cleaned).split():
            if tok not in STOPWORDS and len(tok) >= 2:
                variants = token_variants(tok)
                tokens |= variants
                for v in list(variants):
                    tokens |= SYNONYMS.get(v, set())
        return tokens

    def _lexical_scores(
        self, text: str, has_faculty: bool = False
    ) -> tuple[np.ndarray, int, float, list[str]]:
        """score per-key topic overlap (0..1) and report distinctive terms absent from the corpus"""
        ignore = STOPWORDS | ENTITY_WORDS | ({"fakultas"} if has_faculty else set())
        topic_words: list[set[str]] = []
        raw_topics: list[str] = []
        missing: list[str] = []
        for w in dict.fromkeys(normalize(text).split()):
            if w in ignore or len(w) < 2:
                continue
            if w not in self.corpus_tokens and len(w) >= 4:
                close = difflib.get_close_matches(w, self.single_word_keywords, n=1, cutoff=0.82)
                if close:
                    w = close[0]
            raw_topics.append(w)
            variants = token_variants(w)
            for v in list(variants):
                variants |= SYNONYMS.get(v, set())
            topic_words.append(variants)
            if len(w) >= 5 and not (variants & self.corpus_tokens):
                missing.append(w)
        if not topic_words:
            for w in dict.fromkeys(normalize(text).split()):
                if w not in STOPWORDS and len(w) >= 2:
                    topic_words.append(token_variants(w))
        if not topic_words:
            return np.zeros(len(self.key_texts), dtype=np.float32), 0, 1.0, []
        in_corpus = (
            sum(1 for variants in topic_words if variants & self.corpus_tokens) / len(topic_words)
        )
        scores = np.array(
            [sum(1 for v in topic_words if v & kt) / len(topic_words) for kt in self.key_tokens],
            dtype=np.float32,
        )
        return scores, len(raw_topics), float(in_corpus), missing

    @staticmethod
    def _detect_programs(text: str) -> set[str]:
        norm = normalize(text)
        return {
            program for program, aliases in PROGRAM_ALIASES.items()
            if any(contains_phrase(norm, alias) for alias in aliases)
        }

    @staticmethod
    def _detect_leaders(text: str) -> set[int]:
        """return matched university_leaders indices, matching longest aliases first so 'wakil rektor 1' beats 'rektor'"""
        norm = normalize(text)
        found: list[tuple[int, int, int, int]] = []  # (length, start, end, leader_index)
        for index, leader in enumerate(UNIVERSITY_LEADERS):
            for alias in leader["aliases"]:
                alias_norm = normalize(alias)
                start = norm.find(alias_norm)
                while start != -1:
                    end = start + len(alias_norm)
                    found.append((len(alias_norm), start, end, index))
                    start = norm.find(alias_norm, start + 1)

        hits: set[int] = set()
        taken: list[tuple[int, int]] = []
        for _, start, end, index in sorted(found, key=lambda f: f[0], reverse=True):
            if any(start < t_end and t_start < end for t_start, t_end in taken):
                continue
            taken.append((start, end))
            hits.add(index)
        return hits

    @staticmethod
    def _detect_attributes(text: str) -> set[str]:
        norm = normalize(text)
        attrs = {
            attr for attr, triggers in ATTR_TRIGGERS.items()
            if any(contains_phrase(norm, trigger) for trigger in triggers)
        }
        # treat "where is unai" as an address query only when campus/unai is named
        asks_where = (
            contains_phrase(norm, "di mana")
            or re.search(r"\b(dimana|where|located)\b", norm) is not None
        )
        mentions_campus = bool(re.search(
            r"\b(unai|universitas|kampus|advent)\b", norm))
        if asks_where and mentions_campus:
            attrs.add("alamat")
        return attrs

    def session(self, session_id: str | None) -> SessionState:
        if not session_id:
            return SessionState()
        with self._sessions_lock:
            state = self.sessions.pop(session_id, None) or SessionState()
            self.sessions[session_id] = state
            while len(self.sessions) > 1000:
                self.sessions.popitem(last=False)
            return state

    def keyword_level(self, text: str) -> str:
        """classify campus keyword confidence as 'strong', 'weak', or 'none'"""
        text = expand_slang(text)
        norm = normalize(text)
        tokens: set[str] = set()
        for tok in norm.split():
            tokens |= token_variants(tok)
        if detect_faculties(text, include_weak=False):
            return "strong"

        def has_any(keywords: set[str]) -> bool:
            for kw in keywords:
                if " " in kw:
                    if contains_phrase(norm, kw):
                        return True
                elif kw in tokens:
                    return True
            return False

        if has_any(self.strong_keywords):
            return "strong"
        # tolerate minor typos (e.g. "akreditsi", "fakultsa")
        for tok in tokens:
            if len(tok) >= 4 and tok not in STOPWORDS and tok not in self.corpus_tokens:
                close = difflib.get_close_matches(tok, self.single_word_keywords, n=1, cutoff=0.84)
                if close:
                    return "strong" if close[0] in self.strong_keywords else "weak"
        if has_any(self.weak_keywords):
            return "weak"
        return "none"

    @staticmethod
    def mentions_other_university(text: str) -> bool:
        norm = normalize(text)
        if any(contains_phrase(norm, u) for u in OTHER_UNIVERSITIES):
            return True
        return any(re.search(rf"\b{u}\b", text) for u in OTHER_UNIVERSITIES_UPPER)

    @staticmethod
    def mentions_non_campus_topic(text: str) -> bool:
        """return true for off-campus topics unless unai or a faculty is also mentioned"""
        norm = normalize(expand_slang(text))
        if not norm:
            return False
        if detect_faculties(text):
            return False
        if re.search(
                r"\b(unai|universitas advent indonesia|advent|kampus|campus|"
                r"fakultas|faculty|universitas|university)\b", norm):
            return False
        return any(contains_phrase(norm, topic) for topic in NON_CAMPUS_TOPICS)

    @staticmethod
    def mentions_non_unai_program(text: str) -> bool:
        """return true for study programs unai does not offer (e.g. civil engineering)"""
        norm = normalize(expand_slang(text))
        if any(contains_phrase(norm, program) for program in NON_UNAI_PROGRAMS):
            return True
        # reject phrases like "rekayasa perangkat lunak" only when asked as a degree program, not a course
        asks_program = re.search(r"\b(jurusan|prodi|program studi)\b", norm) is not None
        return asks_program and any(
            contains_phrase(norm, phrase) for phrase in NON_UNAI_PROGRAM_PHRASES)

    @staticmethod
    def small_talk_kind(text: str) -> str | None:
        norm = normalize(text)
        if not norm:
            return None
        rest = GREETING_RE.sub("", norm).strip()
        if not rest:
            return "greeting"
        for kind, pattern, _ in SMALL_TALK:
            if pattern.fullmatch(rest):
                return kind
        return None

    @staticmethod
    def small_talk_fallback(kind: str, lang: str = "id") -> str:
        return msg(kind if kind in MSG else "greeting", lang)

    @staticmethod
    def strip_greeting(text: str) -> str:
        stripped = re.sub(
            r"^\s*(hai+|hi+|halo+|hallo+|hello+|hey+|permisi|selamat (pagi|siang|sore|malam)|shalom)"
            r"([ ,]+(min|admin|kak|kakak|bot|pak|bu))?[\s,!.]*", "", text, flags=re.IGNORECASE)
        return stripped or text

    def retrieve(self, text: str, state: SessionState) -> RetrievalResult:
        text = expand_slang(text)
        if self.mentions_other_university(text):
            state.last_in_domain = False
            return RetrievalResult("reject", level="none", query=text)
        if self.mentions_non_unai_program(text):
            state.last_in_domain = True
            return RetrievalResult("not_found", level="none", query=text)
        if self.mentions_non_campus_topic(text):
            state.last_in_domain = False
            return RetrievalResult("reject", level="none", query=text)

        # match explicit worship events (vesper, sabat, pa) before keyword_level so they are not dropped as 'none'
        events = self._worship_event_indices(text)
        if events:
            entries = [self.kb.entries[i] for i in events]
            sources: list[str] = []
            for entry in entries:
                if entry.source not in sources:
                    sources.append(entry.source)
            state.last_in_domain = True
            return RetrievalResult(
                "ok", entries=entries, score=1.0, sources=sources,
                level="strong", query=text,
            )

        level = self.keyword_level(text)
        if level == "none":
            state.last_in_domain = False
            return RetrievalResult("reject", level="none", query=text)

        q_facs = detect_faculties(text)
        norm = normalize(text)
        university_level = any(contains_phrase(norm, w) for w in UNIVERSITY_LEVEL_WORDS)
        # acronym definition queries (e.g. "apa itu ospek?") are standalone and should not inherit prior faculty context
        asks_acronym = bool(
            re.search(r"\b(?:apa itu|apa arti|kepanjangan|singkatan)\b", norm)
            and any(re.search(rf"\b{code.lower()}\b", norm) for code in ACRONYM_EXPANSIONS)
        )
        context_used = bool(not q_facs and state.last_faculty and state.last_in_domain
                            and not university_level and not asks_acronym)
        query = f"{text} {FACULTY_NAMES[state.last_faculty]}" if context_used else text

        q_vec, q_vec_exp = self.encoder.encode([query, expand_acronyms(query)])
        cos_scores = np.maximum(self.key_vectors @ q_vec, self.key_vectors_exp @ q_vec_exp)
        n = len(self.kb.entries)
        raw_scores = np.full(n, -1.0, dtype=np.float32)
        np.maximum.at(raw_scores, self.key_owner_arr, cos_scores)
        raw_best = float(raw_scores.max())

        if level == "weak" and not state.last_in_domain:
            ood_best = float(max((self.ood_vectors @ q_vec).max(), (self.ood_vectors @ q_vec_exp).max()))
            if ood_best > raw_best:
                state.last_in_domain = False
                return RetrievalResult("reject", score=raw_best, level=level, query=query)

        lex_key_scores, n_topics, in_corpus, missing_terms = self._lexical_scores(
            query, bool(q_facs or context_used))
        if level == "weak" and not state.last_in_domain and (in_corpus < 0.60 or float(lex_key_scores.max()) < 0.50):
            state.last_in_domain = False
            return RetrievalResult("reject", score=raw_best, level=level, query=query)
        # return not_found if a distinctive term never appears in the corpus, avoiding unrelated fallback matches
        if missing_terms and level == "strong":
            state.last_in_domain = True
            return RetrievalResult("not_found", score=raw_best, level=level, query=query)
        if n_topics >= 1 and (in_corpus < 0.30 or float(lex_key_scores.max()) == 0.0):
            state.last_in_domain = level == "strong"
            status = "not_found" if (level == "strong" or state.last_in_domain) else "reject"
            return RetrievalResult(status, score=raw_best, level=level, query=query)
        if ("jumlah mahasiswa" in norm) or ("kapan" in norm and "wisuda" in norm):
            state.last_in_domain = True
            return RetrievalResult("not_found", score=raw_best, level=level, query=query)

        q_programs = self._detect_programs(text)
        q_attrs = self._detect_attributes(text)
        list_query = bool(LIST_QUERY_RE.search(norm))
        contact_query = bool(CONTACT_QUERY_RE.search(norm))

        # verify requested attributes actually exist for the target faculty or general corpus
        if q_attrs:
            if q_facs:
                available = any(q_attrs & self.faculty_attrs.get(fac, set()) for fac in q_facs)
            elif university_level or contact_query:
                contact_like = {"alamat", "telepon", "email", "website"}
                wanted_contact = q_attrs & contact_like
                non_contact = q_attrs - contact_like
                available = (
                    wanted_contact <= self.general_headline_attrs
                    and (not non_contact or bool(non_contact & self.general_attrs))
                )
            else:
                available = bool(q_attrs & self.general_attrs) or any(
                    q_attrs & attrs for attrs in self.faculty_attrs.values())
            if not available:
                state.last_in_domain = True
                return RetrievalResult("not_found", score=raw_best, level=level, query=query)

        # require study program and requested attribute to co-occur on the same entry
        if q_programs and q_attrs:
            consistent = False
            for i in range(n):
                if q_facs and self.entry_faculty[i] not in q_facs:
                    continue
                programs = self.entry_programs[i]
                if programs and not (programs & q_programs):
                    continue
                if self.entry_attr_headline[i] & q_attrs:
                    consistent = True
                    break
            if not consistent:
                state.last_in_domain = True
                return RetrievalResult("not_found", score=raw_best, level=level, query=query)

        key_scores = cos_scores + LEXICAL_WEIGHT * lex_key_scores + 0.15 * (lex_key_scores >= 0.99)
        if not q_facs and not context_used:
            key_scores = key_scores - FACULTY_MISMATCH * self.key_names_faculty
        entry_scores = np.full(n, -1.0, dtype=np.float32)
        np.maximum.at(entry_scores, self.key_owner_arr, key_scores)
        entry_lex = np.zeros(n, dtype=np.float32)
        np.maximum.at(entry_lex, self.key_owner_arr, lex_key_scores)

        adjusted = entry_scores.copy()
        for i, entry in enumerate(self.kb.entries):
            if entry.faculty in {"FEKON", "FFIL", "FTI"} and entry.source.startswith("Informasi"):
                adjusted[i] -= 0.12
        if q_facs:
            for i, fac in enumerate(self.entry_faculty):
                if fac is None:
                    adjusted[i] -= GENERAL_PENALTY
                elif fac in q_facs:
                    adjusted[i] += FACULTY_BOOST
                else:
                    adjusted[i] = -1.0
        elif context_used:
            for i, fac in enumerate(self.entry_faculty):
                if fac == state.last_faculty:
                    adjusted[i] += FACULTY_BOOST
        elif university_level:
            for i, fac in enumerate(self.entry_faculty):
                if fac is None:
                    adjusted[i] += UNIVERSITY_BOOST
                else:
                    adjusted[i] -= UNIVERSITY_FACULTY_PENALTY

        if q_programs or q_attrs or list_query or contact_query:
            for i, entry in enumerate(self.kb.entries):
                if adjusted[i] < -0.5:
                    continue
                blob = self.entry_program_blob[i]
                if contact_query and entry.kind == "row" and "tautan penting" in normalize(entry.heading):
                    adjusted[i] -= 0.30
                # boost contact faqs only for the asked faculty or general info so one faculty does not override campus address
                faculty_contact = contact_query and bool(q_facs) and entry.faculty in q_facs
                general_contact = contact_query and not q_facs and entry.faculty is None
                if (faculty_contact or general_contact) and entry.kind == "faq" and any(
                        contains_phrase(blob, word)
                        for word in ("menghubungi", "kontak", "telepon", "alamat", "email")):
                    adjusted[i] += CONTACT_FAQ_BOOST
                if q_programs and any(contains_phrase(blob, p) for p in q_programs):
                    adjusted[i] += PROGRAM_BOOST
                if q_attrs & self.entry_attr_flags[i]:
                    adjusted[i] += ATTR_ROW_BOOST if entry.kind == "row" else ATTR_OTHER_BOOST
                    if (university_level and not q_facs and entry.faculty is None
                            and q_attrs & self.entry_attr_headline[i]):
                        adjusted[i] += UNIVERSITY_ATTR_BOOST
                elif q_attrs and entry.faculty in q_facs:
                    adjusted[i] -= ATTR_MISS_PENALTY
                if q_attrs and "sejarah" not in q_attrs and "sejarah" in blob:
                    adjusted[i] -= HISTORY_PENALTY
                if list_query and entry.kind == "faq" and (
                        "apa saja" in blob or "apa aja" in blob or "daftar" in blob):
                    adjusted[i] += LIST_BOOST
                if POINTER_ANSWER_RE.search(entry.answer):
                    adjusted[i] -= POINTER_ANSWER_PENALTY

        # multi-leader queries ("siapa pr1, pr2, dan pr3?") synthesize one entry directly to prevent llm invention
        q_leaders = self._detect_leaders(text)
        if len(q_leaders) >= 2:
            lines = []
            for index in sorted(q_leaders):
                leader = UNIVERSITY_LEADERS[index]
                tag = f" ({leader['short']})" if leader["short"] else ""
                lines.append(f"- **{leader['role']}{tag}:** {leader['name']}")
            entry = Entry(kind="section", answer="Pimpinan UNAI:\n" + "\n".join(lines),
                          keys=[], source="kode: pimpinan UNAI", heading="Pimpinan UNAI")
            state.last_in_domain = True
            return RetrievalResult(
                "ok", entries=[entry], score=1.0, sources=[entry.source],
                level=level, query=query,
            )

        # combined leader + faculty queries ("siapa dekan fti dan rektor unai?") return both entries together
        if len(q_leaders) == 1 and len(q_facs) == 1 and re.search(r"\bdan\b|\batau\b|,", norm):
            leader = UNIVERSITY_LEADERS[next(iter(q_leaders))]
            fac = next(iter(q_facs))
            fac_candidates = [i for i in range(n)
                              if self.entry_faculty[i] == fac and adjusted[i] > -0.5]
            if fac_candidates:
                fac_best = max(fac_candidates, key=lambda i: adjusted[i])
                leader_entry = Entry(
                    kind="faq", answer=f"{leader['role']}: {leader['name']}",
                    keys=[], source="kode: pimpinan UNAI", heading="Pimpinan UNAI")
                fac_entry = self.kb.entries[fac_best]
                sources = [leader_entry.source]
                if fac_entry.source not in sources:
                    sources.append(fac_entry.source)
                state.last_in_domain = True
                state.last_faculty = fac
                return RetrievalResult(
                    "ok", entries=[leader_entry, fac_entry],
                    score=float(adjusted[fac_best]), sources=sources,
                    level=level, query=query,
                )

        # boost the requested leader role and demote other roles when a single leader is named
        if len(q_leaders) == 1:
            wanted = UNIVERSITY_LEADERS[next(iter(q_leaders))]
            role_norm = normalize(wanted["role"])
            for i, entry in enumerate(self.kb.entries):
                if adjusted[i] < -0.5:
                    continue
                blob = normalize(entry.answer)
                if role_norm in blob:
                    adjusted[i] += LEADER_ROLE_BOOST
                elif any(normalize(l["role"]) in blob for l in UNIVERSITY_LEADERS):
                    adjusted[i] -= LEADER_ROLE_PENALTY

        # exclude entries belonging to a different study program while keeping general faculty entries
        if q_programs:
            for i, programs in enumerate(self.entry_programs):
                if programs and not (programs & q_programs):
                    adjusted[i] = -1.0

        # filter to entries containing the requested attribute so unrelated high-cosine sections do not win
        if q_attrs:
            keep = {
                i for i in range(n)
                if self.entry_attr_all[i] & q_attrs and adjusted[i] > -0.5
            }
            if keep:
                for i in range(n):
                    if i not in keep:
                        adjusted[i] = -1.0

        order = np.argsort(-adjusted)
        best_idx = int(order[0])
        best = float(adjusted[best_idx])
        threshold = ANSWER_THRESHOLD
        if level == "weak" and not state.last_in_domain:
            threshold = WEAK_THRESHOLD
        if best < threshold or raw_best < threshold or (
                n_topics >= 1 and float(entry_lex[best_idx]) == 0.0 and best < threshold + 0.35):
            if level == "weak" and not state.last_in_domain:
                return RetrievalResult("reject", score=best, level=level, query=query)
            state.last_in_domain = level == "strong"
            return RetrievalResult("not_found", score=best, level=level, query=query)

        # without a named faculty, prefer general unai info or group near-tied faculties into a multi-reply
        chosen = [best_idx]
        if not q_facs and not context_used:
            near = [int(i) for i in order[:40]
                    if adjusted[i] >= best - AMBIGUITY_MARGIN and entry_lex[i] >= entry_lex[best_idx]]
            general = [i for i in near if self.entry_faculty[i] is None]
            if self.entry_faculty[best_idx] is not None and general:
                chosen = [general[0]]
            elif self.entry_faculty[best_idx] is not None:
                seen_fac = {self.entry_faculty[best_idx]}
                for i in near[1:]:
                    fac = self.entry_faculty[i]
                    if fac not in seen_fac and self.kb.entries[i].kind == self.kb.entries[best_idx].kind:
                        seen_fac.add(fac)
                        chosen.append(i)

        # return complete worship schedules for broad queries, or exact rows for named events
        worship = self._worship_event_indices(text)
        if not worship:
            worship = self._worship_schedule_indices(text)
        if worship:
            chosen = worship

        state.last_in_domain = True
        if len(q_facs) == 1:
            state.last_faculty = next(iter(q_facs))
        elif university_level and not q_facs:
            state.last_faculty = None
        elif len(chosen) == 1 and self.entry_faculty[chosen[0]] and (context_used or q_facs):
            state.last_faculty = self.entry_faculty[chosen[0]]

        entries = [self.kb.entries[i] for i in chosen]
        sources: list[str] = []
        for entry in entries:
            if entry.source not in sources:
                sources.append(entry.source)
        return RetrievalResult(
            "ok", entries=entries, score=best, sources=sources,
            level=level, query=query, used_context=context_used,
        )

    def _worship_event_indices(self, text: str) -> list[int]:
        """return matching row indices in data_worship_dining.docx for explicitly named worship events"""
        norm = normalize(text)
        events: list[str] = []
        if "malam phd" in norm or re.search(r"\bphd\b", norm):
            events.append("Worship Malam PHD")
        if re.search(r"\brabu\s+malam\b", norm):
            events.append("Worship Rabu Malam")
        if re.search(r"\bvesper\b", norm):
            events.append("Worship Vesper")
        if re.search(r"\b(?:sabat|sabbath)\b", norm):
            events.append("Worship Sabbath")
        if re.search(r"\bpemuda\s+advent\b|\bpa\b", norm):
            events.append("Worship PA")
        if WORSHIP_SCHEDULE_RE.search(text):
            if re.search(r"\bpagi\b", norm):
                events.append("Worship Pagi")
            if re.search(r"\bsore\b", norm):
                events.append("Worship Sore")
        if not events:
            return []

        if re.search(r"\b(?:putri|puteri)\b", norm):
            heading = "Jadwal Worship Asrama Putri"
        elif re.search(r"\b(?:putra|putera|putro)\b", norm):
            heading = "Jadwal Worship Asrama Putera"
        else:
            heading = "Jadwal Worship Asrama Putera"

        found: list[int] = []
        for event in events:
            wanted = normalize(event)
            for i, entry in enumerate(self.kb.entries):
                if (entry.kind == "row"
                        and entry.source == "Data_Worship_Dining.docx"
                        and entry.heading == heading
                        and f" {wanted} " in f" {normalize(entry.answer)} "
                        and i not in found):
                    found.append(i)
                    break
        return found

    def _worship_schedule_indices(self, text: str) -> list[int]:
        """return full dorm worship schedule section indices when no specific event or day is named"""
        if not WORSHIP_SCHEDULE_RE.search(text) or WORSHIP_EVENT_RE.search(text):
            return []
        norm = normalize(text)
        if re.search(r"\b(?:putri|puteri)\b", norm):
            headings = {"Jadwal Worship Asrama Putri"}
        elif re.search(r"\b(?:putra|putera|putro)\b", norm):
            headings = {"Jadwal Worship Asrama Putera"}
        else:
            headings = {"Jadwal Worship Asrama Putera", "Jadwal Worship Asrama Putri"}
        found: list[int] = []
        seen: set[str] = set()
        for i, entry in enumerate(self.kb.entries):
            if (entry.kind == "section"
                    and entry.source == "Data_Worship_Dining.docx"
                    and entry.heading in headings
                    and entry.heading not in seen):
                seen.add(entry.heading)
                found.append(i)
        return found

    def pick_lead_in(self, state: SessionState, multi: bool) -> str:
        """rotate extractive lead-ins per session, skipping greetings on follow-up turns"""
        pool = LEAD_INS_FOLLOWUP if state.answered else (
            LEAD_INS_MULTI if multi else LEAD_INS)
        options = [text for text in pool if text != state.last_lead_in]
        chosen = options[state.answered % len(options)] if options else ""
        state.last_lead_in = chosen
        state.answered += 1
        return chosen

    def render_extractive(self, entries: list[Entry],
                          state: SessionState | None = None) -> str:
        """format verbatim campus entries with a rotated lead-in when the llm is inactive"""
        bodies = [self.render_entry(entry, with_label=len(entries) > 1) for entry in entries]
        bodies = list(dict.fromkeys(bodies))
        body = "\n\n".join(bodies)
        if state is None:
            return body
        lead = self.pick_lead_in(state, multi=len(bodies) > 1)
        state.last_opening = body
        return f"{lead}\n\n{body}" if lead else body

    def render_entry(self, entry: Entry, with_label: bool = False) -> str:
        if entry.unavailable:
            site = self.kb.faculty_websites.get(entry.faculty or "", UNAI_WEBSITE)
            text = (f"{MSG_UNAVAILABLE_PREFIX} Silakan hubungi bagian Penerimaan Mahasiswa Baru "
                    f"melalui {PMB_WEBSITE} atau kunjungi {site} untuk informasi terbaru.")
        else:
            text = entry.answer
        if with_label and entry.faculty and not text.startswith("**"):
            text = f"**{FACULTY_NAMES[entry.faculty]}**\n{text}"
        # only table rows are pure key-value pairs; keep faq and section prose as normalized bullets
        return to_bullets(text) if entry.kind == "row" else normalize_bullets(text)

    def render_context(self, entries: list[Entry], budget: int) -> str:
        """render plain-text context blocks for the llm prompt within the character budget"""
        parts: list[str] = []
        seen: set[str] = set()
        remaining = budget
        for entry in entries:
            body = (MSG_UNAVAILABLE_PREFIX if entry.unavailable else entry.answer)
            body = body.replace("**", "").strip()
            signature = normalize(body)
            if signature in seen:
                continue
            seen.add(signature)
            label = entry.label
            if entry.heading and entry.heading.lower() not in label.lower():
                label = f"{entry.label} | {entry.heading}"
            block = f"[{label}]\n{body}"
            if len(block) > remaining:
                block = block[:max(0, remaining)]
            if not block:
                break
            parts.append(block)
            remaining -= len(block)
            if remaining <= 300:
                break
        return "\n\n".join(parts).strip()
