# UNAI Chatbot Technical Documentation

Complete technical specification for the Universitas Advent Indonesia (UNAI) Virtual Assistant (`Chatbot UNAI`). This document covers the system architecture, knowledge base ingestion, hybrid retrieval and ranking engine, domain guardrails, local LLM rewriting, post-generation validation, live web search, HTTP API, CLI, Python library interface, web frontend, and configuration.

## Table of Contents

1. [Architecture and Request Lifecycle](#1-architecture-and-request-lifecycle)
2. [Repository Layout and Module Dependency Map](#2-repository-layout-and-module-dependency-map)
3. [System Requirements and Installation](#3-system-requirements-and-installation)
4. [Knowledge Base Ingestion (`chatbot/knowledge.py`)](#4-knowledge-base-ingestion-chatbotknowledgepy)
5. [Text Normalization and Formatting (`chatbot/textutils.py`)](#5-text-normalization-and-formatting-chatbottextutilspy)
6. [Domain Guardrails and Language Detection](#6-domain-guardrails-and-language-detection)
7. [Hybrid Retrieval, Scoring, and Special Routing (`chatbot/retrieval.py`)](#7-hybrid-retrieval-scoring-and-special-routing-chatbotretrievalpy)
8. [Session Memory (`SessionState`)](#8-session-memory-sessionstate)
9. [Generative Rewriting and Validation (`chatbot/generator.py`, `chatbot/engine.py`)](#9-generative-rewriting-and-validation-chatbotgeneratorpy-chatbotenginepy)
10. [Live News and Official Web Fallback (`chatbot/websearch.py`)](#10-live-news-and-official-web-fallback-chatbotwebsearchpy)
11. [Flask Server and HTTP API (`chatbot/app.py`)](#11-flask-server-and-http-api-chatbotapppy)
12. [CLI and Python Library Interfaces](#12-cli-and-python-library-interfaces)
13. [Web Frontend Architecture (`web/`)](#13-web-frontend-architecture-web)
14. [Configuration Reference (`chatbot/config.py`)](#14-configuration-reference-chatbotconfigpy)
15. [Maintaining and Extending Campus Data](#15-maintaining-and-extending-campus-data)
16. [Verification, Troubleshooting, and Known Limitations](#16-verification-troubleshooting-and-known-limitations)

---

## 1. Architecture and Request Lifecycle

UNAI Chatbot answers user questions strictly from grounded sources. It never answers factual campus questions from LLM parametric memory.

The system has three runtime layers:

- Knowledge layer (`data/` + `chatbot/knowledge.py`): parses 24 official Word `.docx` files into deduplicated `Entry` chunks and injects canonical university leadership records.
- Intelligence layer (`chatbot/textutils.py`, `retrieval.py`, `websearch.py`, `generator.py`, `engine.py`): normalizes slang, enforces campus scope, retrieves candidate entries via multilingual BERT embeddings plus lexical scoring, optionally rewrites answers with a local 4-bit Qwen2.5-1.5B GGUF model, and validates output before delivery.
- Delivery layer (`chatbot/app.py`, `chatbot/unai_bot.py`, `chatbot/__init__.py`, `web/`): exposes the engine over HTTP/JSON, interactive terminal CLI, Python import API, and a browser chat widget embedded in a `unai.edu` website prototype (`web/`).

### End-to-End Pipeline (`UNAIChatbot.ask`)

Every call to `UNAIChatbot.ask(message, session_id=None)` runs in this exact sequence:

```mermaid
flowchart TD
    A["Input message (trimmed, max 500 chars)"] --> B{"normalize(text) empty?"}
    B -- Yes --> R_EMP["BotReply(type='empty', mode='ringkas')"]
    B -- No --> C["expand_slang(text) + detect_language(text)"]
    C --> D{"small_talk_kind(text)?"}
    D -- Yes --> R_ST["LLM smalltalk + validate_smalltalk() or canned MSG"]
    D -- No --> E{"mentions_other_university(text)?"}
    E -- Yes --> R_REJ1["BotReply(type='reject')"]
    E -- No --> F{"mentions_non_unai_program(text)?"}
    F -- Yes --> R_NF1["BotReply(type='not_found')"]
    F -- No --> G{"mentions_non_campus_topic(text)?"}
    G -- Yes --> R_REJ2["BotReply(type='reject')"]
    G -- No --> H{"news.is_news_query(text)?"}
    H -- Yes --> R_NEWS["news.search() -> LLM + validate_reply() or extractive"]
    H -- No --> I["strip_greeting(text) -> retriever.retrieve(text, state)"]
    I -- reject --> R_REJ3["BotReply(type='reject')"]
    I -- not_found --> J["news.search_web(text)"]
    J -- Found --> R_WEB["LLM + validate_reply() or extractive (type='web')"]
    J -- Empty --> R_NF2["BotReply(type='not_found')"]
    I -- ok --> K["_answer_from_entries()"]
    K --> L{"Worship event OR LLM not ready?"}
    L -- Yes --> R_EXT["Extractive reply (mode='ringkas')"]
    L -- No --> M["Qwen2.5 answer() -> dedupe opening -> validate_reply()"]
    M -- Pass --> R_AI["ensure_greeting (turn 1) -> BotReply(mode='ai')"]
    M -- Fail --> R_EXT
```

### Dual-Mode Resilience

Every factual path (`answer`, `multi`, `news`, `web`) has an extractive fallback (`mode="ringkas"`). The server still answers accurately when:

- `UNAI_LLM_DISABLE=1` is set.
- The GGUF model is still downloading or loading in its background daemon thread.
- The GGUF model fails to load (insufficient RAM, missing backend, or corrupted file).
- The generated output fails any check in `reject_reason()`.
- The query asks for an explicit single-row worship event, which intentionally bypasses the LLM for precision.

---

## 2. Repository Layout and Module Dependency Map

```text
unai-chatbot/
├── README.md
├── DOCUMENTATION.md
├── GUIDE.md
├── .gitignore
├── data/                         # 24 unique .docx files (602.3 KB total)
├── chatbot/
│   ├── __init__.py               # Public exports: UNAIChatbot, BotReply
│   ├── config.py                 # Standalone configuration (zero local imports)
│   ├── textutils.py              # Text normalization, stemming, DOCX block helpers
│   ├── knowledge.py              # Entry dataclass and KnowledgeBase DOCX parser
│   ├── retrieval.py              # BertEncoder, Retriever, SessionState, RetrievalResult
│   ├── generator.py              # AnswerGenerator (llama.cpp), language & reply validation
│   ├── websearch.py              # NewsItem, parse_feed, NewsSearch (RSS + WP REST API)
│   ├── engine.py                 # BotReply and UNAIChatbot orchestrator
│   ├── app.py                    # Flask server, CORS/no-store headers, /api/* routes
│   ├── unai_bot.py               # Terminal REPL client
│   ├── requirements.txt          # 7 Python dependencies
│   ├── .cache/                   # Runtime SHA-256 keyed .npy embedding arrays
│   └── .models/                  # Runtime auto-downloaded GGUF weights
└── web/                          # Prototype of the unai.edu website hosting the chat widget
    ├── unai_virtual.html         # Prototype UNAI "Tentang Kami" page and floating chat widget
    ├── style.css                 # Responsive light/dark theme and chat styling
    ├── script.js                 # Fetch API client, status polling, Markdown renderer, speech input
    └── Image/
        ├── OIP.jpg               # Header and "Dalam Angka" logo
        ├── sejarah.png           # Historical campus photograph
        ├── banner.jpg            # Local banner image asset
        └── Logo footer.png       # Local footer logo asset
```

### Module Dependency Hierarchy

Modules follow an acyclic dependency graph. Every module supports both package execution (`python -m chatbot.app`) and direct script execution (`python chatbot/app.py`) via a `try: from .X ... except ImportError: from X ...` block.

```text
config.py                (no internal imports)
 ├── textutils.py        (imports: config)
 ├── knowledge.py        (imports: config, textutils)
 ├── generator.py        (imports: config, textutils)
 ├── websearch.py        (imports: config, textutils)
 ├── retrieval.py        (imports: config, knowledge, textutils)
 └── engine.py           (imports: config, generator, knowledge, retrieval, textutils, websearch)
      ├── __init__.py    (imports: engine)
      ├── app.py         (imports: config, engine)
      └── unai_bot.py    (imports: config, engine)
```

---

## 3. System Requirements and Installation

### Runtime Requirements

- Python 3.10 or newer (code uses PEP 604 `X | Y` type annotations with `from __future__ import annotations` and `str.removeprefix`; verified on Python 3.12).
- Operating system: Linux, macOS, or Windows.
- Python packages from `chatbot/requirements.txt`:

| Package | Role |
|---|---|
| `torch` | Runs BERT inference on CUDA if `torch.cuda.is_available()`, else CPU |
| `transformers` | Loads `AutoTokenizer` and `AutoModel` for the embedding model |
| `huggingface_hub` | Downloads BERT weights and the Qwen2.5 GGUF file on first run |
| `numpy` | Matrix-vector cosine similarity and `.npy` cache serialization |
| `python-docx` | Reads Word `.docx` paragraphs, styles, and tables |
| `flask` | HTTP server serving `web/` static files and `/api/*` endpoints |
| `llama-cpp-python` | Loads and runs local 4-bit GGUF inference via `llama.cpp` |

### Hardware and Storage Requirements

| Resource | Extractive Mode (`UNAI_LLM_DISABLE=1`) | Full AI Mode (BERT + Qwen2.5-1.5B Q4_K_M) |
|---|---|---|
| CPU | Any x86_64 or ARM64 CPU | 4+ logical cores recommended (`LLM_THREADS = min(6, os.cpu_count() or 4)`) |
| RAM | 2 GB free minimum (4 GB system RAM recommended) | 4 GB free minimum (8 GB system RAM recommended) |
| GPU | Not required | Optional; accelerates BERT only (`AnswerGenerator` runs `llama.cpp` on CPU) |
| Disk | ~3 GB free (venv + PyTorch CPU + ~470 MB BERT weights + `.cache/`) | ~5 GB free (adds ~1.1 GB `qwen2.5-1.5b-instruct-q4_k_m.gguf` in `chatbot/.models/`); 8+ GB for CUDA PyTorch |

### Build and Setup Commands

No frontend build toolchain is required. Install Python dependencies into an isolated virtual environment using the `llama-cpp-python` CPU wheel index to avoid compiling `llama.cpp` from source:

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r chatbot/requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r chatbot/requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

If no prebuilt wheel matches your OS/Python ABI, `pip` compiles `llama-cpp-python` from source and requires CMake plus a C/C++ compiler (`gcc`/`g++`, `clang`, or MSVC).

### First-Run Downloads

On first startup:

1. `BertEncoder` downloads `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` into the standard Hugging Face cache directory (`~/.cache/huggingface/`).
2. `Retriever` encodes all knowledge keys and out-of-domain examples and writes three `.npy` cache files into `chatbot/.cache/`.
3. Unless `UNAI_LLM_DISABLE` is truthy or `load_model=False`, `AnswerGenerator.start_loading()` spawns daemon thread `llm-loader` to download `qwen2.5-1.5b-instruct-q4_k_m.gguf` from `Qwen/Qwen2.5-1.5B-Instruct-GGUF` into `chatbot/.models/` and initialize `Llama(...)`.

---

## 4. Knowledge Base Ingestion (`chatbot/knowledge.py`)

`KnowledgeBase(data_dir)` scans `data_dir` for all `*.docx` files (excluding temporary Office lock files starting with `~$`), deduplicates identical files by SHA-256 content hash, and parses them into a list of `Entry` objects.

### `Entry` Data Structure

```python
@dataclass
class Entry:
    kind: str                      # "faq" | "section" | "row"
    answer: str                    # Verbatim grounded text from data/ or code
    keys: list[str]                # One or more search keys embedded by BERT
    source: str                    # Source .docx filename or "kode: pimpinan UNAI"
    faculty: str | None = None     # Faculty code (FEKON, FFIL, FTI, FKIP, FMIPA, FIK) or None
    unavailable: bool = False      # True when answer contains "[BELUM TERSEDIA]"
    heading: str = ""              # Origin section title used in intent ranking
```

`entry.label` returns `FACULTY_NAMES[entry.faculty]` when `faculty` is set, or `"Informasi Umum UNAI"` otherwise.

### Corpus Inventory (`data/`)

The repository contains 24 unique `.docx` files totaling 602.3 KB (zero duplicates). `KnowledgeBase` routes each document based on its first non-empty paragraph (`_doc_title`):

- **Faculty documents (6 files)**, routed to `_parse_faculty_doc` because the document title starts with `"Data Fakultas"` (case-insensitive):
  - `Data_Fakultas_Ekonomi.docx` (`FEKON`)
  - `Data_Fakultas_Filsafat.docx` (`FFIL`)
  - `Data_Fakultas_Ilmu_Keperawatan.docx` (`FIK`)
  - `Data_Fakultas_Keguruan_dan_Ilmu_Pendidikan.docx` (`FKIP`)
  - `Data_Fakultas_Matematika_dan_Ilmu_Pengetahuan_Alam.docx` (`FMIPA`)
  - `Data_Fakultas_Teknologi_Informasi.docx` (`FTI`)
- **General documents (18 files)**, routed to `_parse_general_doc`:
  - `Data_Asrama_UNAI.docx`
  - `Data_Biaya_Kuliah_UNAI.docx`
  - `Data_Informasi_Publik_dan_E-Brochure_UNAI.docx`
  - `Data_Kafetaria_UNAI.docx`
  - `Data_Kampus_Ministry_UNAI.docx`
  - `Data_LPPM_UNAI.docx`
  - `Data_Mahasiswa_Asing_UNAI.docx`
  - `Data_Pedoman_Akademik_UNAI.docx`
  - `Data_Pedoman_Kemahasiswaan_UNAI.docx`
  - `Data_Penerimaan_dan_Beasiswa_UNAI.docx`
  - `Data_Penjaminan_Mutu_dan_Akreditasi_UNAI.docx`
  - `Data_Perpustakaan_UNAI.docx`
  - `Data_Profil_dan_Sejarah_UNAI.docx`
  - `Data_Struktur_Organisasi_UNAI.docx`
  - `Data_Unit_Kegiatan_Mahasiswa_UNAI.docx`
  - `Data_Worship_Dining.docx`
  - `Informasi_Universitas_Advent_Indonesia.docx`
  - `dataset_pmb_unai.docx`

Exact runtime entry counts depend on document contents and are reported live by `GET /api/status` (`entries`, `files`).

### Parsing Rules and Edge Cases

- Document order preservation: `iter_blocks(doc)` iterates raw XML body children (`w:p` and `w:tbl`) so tables stay attached to their preceding heading.
- Heading recognition: `_parse_faculty_doc` matches Word styles `Heading 1`, `Heading 2`, and `Heading 3` (`HEADING_RE`), skips `Title` paragraphs and pre-heading metadata, and auto-fixes copy-paste heading errors where another faculty's name accidentally appears in a faculty document (`fix_heading`). `_parse_general_doc` matches Word `Heading N` styles (clamped to level 3) and plain-text Markdown headings (`#`, `##`, `###` via `MARKDOWN_HEADING_RE`), skips cover lines starting with `"data persiapan untuk"` or `"dokumen ini berisi"` (`COVER_PREFIXES`) and horizontal rules (`---`, `===`, `***`), and turns each preamble paragraph of headingless documents into its own section via `_add_loose_paragraph` with automatic key enrichment for street addresses (`jl.`, `jalan`, `40559`), Indonesian phone numbers (`+62`), and `@` emails.
- Merged H1 and child sections: for every `Heading 1` section that has non-skipped child sections (for example "Visi, Misi, dan Tujuan"), both parsers emit an additional combined `section` entry if its formatted length is 1,800 characters or fewer.
- Dual table indexing: every table row is included in its parent `section` body and emitted as a standalone `row` entry (`**label**\nkey: value`) so attribute queries like `"berapa SKS Teknik Informatika?"` retrieve one precise fact. Rows whose key is in `SKIPPED_ROW_KEYS` (`"perlu dilengkapi"`, `"catatan kurikulum"`) or `REDUNDANT_ROW_KEYS` (`"nama fakultas"`, `"universitas"`), or whose value matches `INTERNAL_NOTE_RE`, are skipped. Inline `Sumber:`, `Source:`, and `Citation:` lines inside cells are stripped. Any `Website` row belonging to a faculty is recorded in `kb.faculty_websites[row_fac]`.
- FAQ parsing: sections whose title contains `"faq"`, `"tanya jawab"`, or `"q&a"` are routed to `_parse_faq`. It accepts both explicit format (`1. Question`, `Variasi: alt1 | alt2`, `Jawaban: ...`) and plain format (answer directly in the paragraph following the numbered question, as in `dataset_pmb_unai.docx`). Lines matching `NOTE_LINE_RE` (`Catatan:`, `Sumber:`, `Source:`, `Sources:`, `Citation:`) are skipped.
- Section pointer resolution: in general documents, numbered headings populate a `bodies[section_number]` map. When a FAQ answer contains `"bagian N"` (`POINTER_SENTENCE_RE`), `resolve_section_pointers()` substitutes the referenced section's body (truncated at `MAX_POINTER_BODY = 1200` chars on a newline boundary) or removes the dangling reference if unresolved. `KnowledgeBase._add()` also strips residual inline pointers (`(lihat bagian 9)`) via `strip_section_pointers()`.
- Internal notes and skipped headings: sections titled `"perlu dilengkapi"` or `"hal yang perlu dicek"` (`SKIPPED_HEADINGS`) and their descendants are excluded. Lines matching `INTERNAL_NOTE_RE` (draft notes, `[BELUM TERSEDIA]`, `[KONFIRMASI PER PRODI]`, `"ada di data fakultas"`) are filtered out of sections. FAQ entries containing `[BELUM TERSEDIA]` are kept with `unavailable=True` so `render_entry()` can direct the user to `PMB_WEBSITE` and the faculty website.
- Entry deduplication: `_add()` computes `(entry.kind, normalize(entry.answer), entry.faculty)` and skips exact duplicates; search keys on each entry are deduplicated in order.

### Canonical University Leadership (`_add_university_leaders`)

Because source `.docx` files spell leadership names inconsistently (for example `"Milton T. Pardosi"` vs `"Milton Pardosi"`, or omitted degrees), `KnowledgeBase` runs `_add_university_leaders()` after loading all files:

1. Applies `LEADER_NAME_FIXES` regex replacements across every loaded entry's `answer` and `keys` to standardize all four leaders' names and degrees. Longest degree tokens (`M.A.R`, `M.B.A`, `D.Min`, `Ph.?D`, etc.) are matched first so `"M.A.R."` is never truncated to `"M.A"` + `"R."`.
2. Appends one combined `section` entry (`source="kode: pimpinan UNAI"`) listing all four leaders and four individual `faq` entries keyed by `"siapa <alias>"` for every alias in `UNIVERSITY_LEADERS`:

| Role | Short Code | Canonical Name |
|---|---|---|
| Rektor | (none) | Dr. Milton Pardosi, M.A.R. |
| Wakil Rektor 1 Bidang Akademik | PR1 | Prof. Caroline V. Katemba, MA., TESL Ph.D |
| Wakil Rektor 2 Bidang Keuangan | PR2 | Harlyn L. Siagian, SE., M.B.A., Ph.D |
| Wakil Rektor 3 Bidang Kemahasiswaan | PR3 | Dr. Gerry C. J. Takaria, D.Min. |

---

## 5. Text Normalization and Formatting (`chatbot/textutils.py`)

`textutils.py` provides pure text and DOCX utilities shared across ingestion, retrieval, and validation:

| Function | Behavior |
|---|---|
| `normalize(text)` | Lowercases text, replaces `&` with `" dan "`, strips non-alphanumeric characters to single spaces, trims whitespace. |
| `clean(text)` | Replaces non-breaking spaces (`\xa0`), collapses horizontal spaces per line, drops blank lines. |
| `strip_numbering(text)` | Removes leading section numbering such as `1.`, `2.1`, or `3.2.1.`. |
| `contains_phrase(norm_text, phrase)` | Space-padded exact boundary match (`f" {phrase} " in f" {norm_text} "`). |
| `strip_section_pointers(text)` | Strips inline cross-references (`(lihat bagian 9)`, `rincian di bagian 4.`) and cleans leftover punctuation. |
| `expand_slang(text)` | Applied to user queries only (never to `.docx` corpus). Runs 33 multi-word `SLANG_PHRASES` (longest first) via word-boundary lookarounds `(?<!\w)...(?!\w)`, then 169 single-word `SLANG_WORDS` via `\b...\b`. Maps legacy `"fe"` and `"fekon"` to `"fakultas ekonomi"`. |
| `expand_acronyms(text)` | Expands `\bunai\b` to `"Universitas Advent Indonesia"` and each faculty code (`FEKON`, `FFIL`, `FTI`, `FKIP`, `FMIPA`, `FIK`) to its full Indonesian name prior to secondary BERT encoding. |
| `token_variants(token)` | Lightweight Indonesian morphological stemmer. Generates a set containing the original token plus variants after stripping enclitics (`nya`, `kah`, `lah`, `pun` if remainder >= 3 chars), prefixes (`meng`, `mem`, `men`, `peng`, `pem`, `pen`, `ber`, `per`, `me`, `pe`, `di`, `ter` if remainder >= 4 chars), and suffixes (`kan`, `an` if remainder >= 4 chars). |
| `detect_faculties(text, include_weak=True)` | Matches `FACULTY_ALIASES_STRONG` (and optionally `FACULTY_ALIASES_WEAK`) longest-first, replacing matched spans with `" # "` to prevent sub-phrase overlap. Also checks case-sensitive uppercase codes in `FACULTY_ALIASES_UPPER` (`TI`, `SI`, `IT` for `FTI`; `NERS` for `FIK`). |
| `faculty_from_title(title)` | Returns the faculty code if `normalize(FACULTY_NAMES[code])` appears in `normalize(title)`. |
| `normalize_bullets(text)` | Standardizes leading `-`, `*`, or `•` markers to `"- "` for `faq` and `section` entries. |
| `to_bullets(text)` | Formats `row` entries by converting `Label: value` lines (where `len(label) <= 40`, no trailing sentence punctuation, not a URL scheme) into `"- **Label:** value"` while preserving headings, bullets, and indented sub-bullets. |
| `iter_blocks(doc)` / `table_rows(table)` | Iterates paragraphs and tables in document order; deduplicates horizontally merged cells inside Word tables. |

---

## 6. Domain Guardrails and Language Detection

### Input Truncation and Language Detection

1. `UNAIChatbot.ask()` strips whitespace and truncates input to 500 characters (matching `maxlength="500"` in `web/unai_virtual.html` and `.slice(0, 500)` in `web/script.js`).
2. `detect_language(text)` (in `generator.py`) counts word hits against `INDONESIAN_MARKERS` (47 words) and `ENGLISH_MARKERS` (60 words). It returns `"en"` strictly when `en_hits > id_hits`, and defaults to `"id"` on ties or zero hits.
3. The detected language controls canned messages (`msg(key, lang)`), the explicit first-line language directive in LLM prompts (`language_line(lang)`), the app-level opening greeting (`"Hello!"` vs `"Halo!"`), and validator language checks (`_matches_language`).

### Small Talk Handling

`Retriever.small_talk_kind(text)` strips leading greetings via `GREETING_RE`. If nothing remains, it returns `"greeting"`. Otherwise it matches the remainder against `SMALL_TALK` regexes for `"thanks"`, `"bye"`, and `"help"`. When the LLM is ready, `_small_talk()` calls `generator.converse()` (temperature `0.5`, max `120` tokens) and validates the reply with `validate_smalltalk()` (length 8 to 400 chars, no template tokens, no `"konteks"`/`"context"`, matching language, and at least one expected keyword from `SMALLTALK_KEYWORDS[kind]`). On failure or offline LLM, it returns `msg(kind, lang)`.

### Scope Enforcement Order

To distinguish off-topic queries (`reject`) from valid UNAI questions about unavailable topics (`not_found`), guardrails execute in strict order in both `engine.py` and `retrieval.py`:

1. **Other universities -> `reject`**: `mentions_other_university(text)` checks 30 lowercase names (`OTHER_UNIVERSITIES`, such as `"itb"`, `"ugm"`, `"unpad"`, `"harvard"`) and 9 case-sensitive uppercase abbreviations (`OTHER_UNIVERSITIES_UPPER`: `UI`, `ITS`, `UB`, `MIT`, `NUS`, `UPI`, `UPH`, `UNY`, `UMN`).
2. **Non-UNAI study programs -> `not_found`**: `mentions_non_unai_program(text)` checks 28 study programs absent from UNAI (`NON_UNAI_PROGRAMS`, such as `"teknik sipil"`, `"kedokteran"`, `"hukum"`, `"ilmu komputer"`, `"pariwisata"`). It also checks 7 `NON_UNAI_PROGRAM_PHRASES` (`"rekayasa perangkat lunak"`, `"sains data"`, `"kecerdasan buatan"`, `"cyber security"`, etc.) only when accompanied by `"jurusan"`, `"prodi"`, or `"program studi"`, so questions about the *course* Rekayasa Perangkat Lunak inside Teknik Informatika are still answered. Because this check runs before non-campus topic rejection, `"pariwisata"` returns `not_found` instead of `reject`.
3. **Non-campus topics -> `reject`**: `mentions_non_campus_topic(text)` checks 65 non-campus terms (`NON_CAMPUS_TOPICS`, combining `NON_UNAI_PROGRAMS` plus politics, sports, weather, crypto, recipes, etc.) only when the query mentions neither UNAI/campus/university terms nor any faculty.
4. **Keyword confidence tiers**: Inside `retrieve()`, `keyword_level(text)` classifies queries into `"strong"`, `"weak"`, or `"none"`:
   - `"strong"`: matches any strong faculty alias, any of the 118 `STRONG_KEYWORDS`, any leader alias (`PR1`, `WR2`, etc.), any harvested uppercase corpus acronym (3+ chars), or any harvested official's surname (4+ chars, excluding academic title tokens) from the loaded `.docx` corpus; or fuzzy-matches a single-word strong keyword via `difflib.get_close_matches(..., cutoff=0.84)`.
   - `"weak"`: matches any of the 93 `WEAK_KEYWORDS` (such as `"alamat"`, `"biaya"`, `"berita"`, `"worship"`, `"breakfast"`, `"lunch"`, `"dinner"`), weak faculty aliases, or fuzzy-matches a single-word weak keyword (`cutoff=0.84`).
   - `"none"`: rejected immediately with `status="reject"`.
5. **Semantic out-of-domain gate (for `weak` queries without active in-domain context)**: Compares query vectors against 52 pre-encoded `OUT_OF_DOMAIN_EXAMPLES` (`ood_vectors`). If `ood_best > raw_best`, or if corpus token coverage `in_corpus < 0.60`, or if `max(lex_key_scores) < 0.50`, the query is rejected (`reject`).
6. **Unknown-term and missing-attribute gates (for `strong` queries)**:
   - Any query word of 5+ characters (after typo correction against `single_word_keywords` at `cutoff=0.82`, stemming, and synonym expansion) that does not exist anywhere in `corpus_tokens` is flagged in `missing_terms`. When `missing_terms` is non-empty and `level == "strong"`, `retrieve()` returns `not_found` (triggering web fallback rather than matching an unrelated section).
   - Queries containing `"jumlah mahasiswa"` or both `"kapan"` and `"wisuda"` return `not_found` directly so they fall through to `www.unai.edu` / `news.unai.edu` instead of stale document text.
   - If the query asks for detected attributes (`ATTR_TRIGGERS`, 21 attribute groups) that do not exist in the target faculty's entries or general entries, or asks for a specific study program (`PROGRAM_ALIASES`, 14 programs) + attribute combination that never co-occur on any valid entry, `retrieve()` returns `not_found`.

---

## 7. Hybrid Retrieval, Scoring, and Special Routing (`chatbot/retrieval.py`)

### BERT Encoder and Disk Cache (`BertEncoder`)

- Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384-dimensional embeddings, max sequence length `MAX_SEQ_LEN = 128`, batch size `32`).
- Pooling: attention-mask weighted mean pooling over `last_hidden_state`, followed by L2 normalization (`p=2, dim=1`), cast to `float32`. Because vectors are unit-normalized, dot products (`@`) equal exact cosine similarity.
- Thread safety: inference is guarded by `BertEncoder._lock`.
- Disk cache (`_load_or_encode`): computes a 16-hex-char SHA-256 prefix over `model_id` joined with all input texts using `\x1f`. Saves arrays as `chatbot/.cache/<tag>_<digest>.npy` for three tags:
  - `kb`: raw entry keys
  - `kbx`: acronym-expanded entry keys (`expand_acronyms`)
  - `ood`: 52 out-of-domain examples
  When any `.docx` file or model ID changes, old `<tag>_*.npy` files are automatically deleted and rebuilt.

### Dual-View Semantic + Lexical Base Score

For each query, `Retriever` encodes `[query, expand_acronyms(query)]` into `(q_vec, q_vec_exp)` and computes per-key scores:

```python
cos_scores = np.maximum(self.key_vectors @ q_vec, self.key_vectors_exp @ q_vec_exp)
key_scores = cos_scores + LEXICAL_WEIGHT * lex_key_scores + 0.15 * (lex_key_scores >= 0.99)
```

- `lex_key_scores` is the fraction (0.0 to 1.0) of query topic words whose stemmed/synonym variant set intersects each key's `_content_tokens` (using 124 entries in `SYNONYMS`).
- A `+0.15` exact-coverage bonus applies when `lex_key_scores >= 0.99`.
- When neither a faculty nor session faculty context is active, keys naming a faculty incur `-FACULTY_MISMATCH` (`-0.035`).
- Key scores collapse to entry scores via `np.maximum.at(entry_scores, key_owner_arr, key_scores)`.

### Intent Adjustments and Filtering

After base scoring, `adjusted` scores are refined per entry:

| Rule | Adjustment | Condition |
|---|---|---|
| Legacy summary de-prioritization | `-0.12` | Entry is `FEKON`, `FFIL`, or `FTI` from a file starting with `"Informasi"` (prefers dedicated faculty `.docx` files) |
| Faculty match / mismatch | `+0.09` / `-0.09` / `-1.0` | When `q_facs` detected: matching faculty `+FACULTY_BOOST`, general `-GENERAL_PENALTY`, other faculties hard-eliminated (`-1.0`) |
| Session faculty context | `+0.09` | When `context_used`: entries matching `state.last_faculty` get `+FACULTY_BOOST` |
| University-level query | `+0.07` / `-0.05` | When `university_level` and no faculty named: general entries `+UNIVERSITY_BOOST`, faculty entries `-UNIVERSITY_FACULTY_PENALTY` |
| Tautan penting penalty | `-0.30` | Contact query on a `row` entry under a `"tautan penting"` heading |
| Contact FAQ boost | `+0.62` | Contact query on matching faculty or general `faq` mentioning contact keywords (`+CONTACT_FAQ_BOOST`) |
| Study program boost | `+0.15` | Entry heading/key matches detected study program (`+PROGRAM_BOOST`) |
| Attribute match boost | `+0.16` / `+0.11` | Entry matches requested attribute (`+ATTR_ROW_BOOST` for `row`, `+ATTR_OTHER_BOOST` otherwise) |
| University attribute headline boost | `+0.15` | University-level query matching general entry's headline attributes (`+UNIVERSITY_ATTR_BOOST`) |
| Missing attribute penalty | `-0.38` | Requested attribute absent from an entry belonging to the requested faculty (`-ATTR_MISS_PENALTY`) |
| History penalty | `-0.13` | Entry mentions `"sejarah"` when user did not ask for history (`-HISTORY_PENALTY`) |
| Study program list boost | `+0.22` | `LIST_QUERY_RE` matches an FAQ containing `"apa saja"`, `"apa aja"`, or `"daftar"` (`+LIST_BOOST`) |
| Pointer answer penalty | `-0.30` | Entry answer matches `POINTER_ANSWER_RE` (`"ada di bagian ..."`) (`-POINTER_ANSWER_PENALTY`) |
| Single leader role boost / penalty | `+0.40` / `-0.25` | Single leader detected: matching role `+LEADER_ROLE_BOOST`, other leader roles `-LEADER_ROLE_PENALTY` |
| Cross-program hard filter | `-1.0` | When `q_programs` detected, entries tied to a disjoint study program are zeroed out (`-1.0`) |
| Attribute hard filter | `-1.0` | When `q_attrs` detected and at least one surviving entry contains the attribute, all other entries are set to `-1.0` |

### Thresholding and Multi-Faculty Selection

- Acceptance threshold: `WEAK_THRESHOLD` (`0.64`) for `weak` queries without active in-domain context, otherwise `ANSWER_THRESHOLD` (`0.50`).
- Rejection / miss condition: `best < threshold` OR `raw_best < threshold` OR (`n_topics >= 1` and `entry_lex[best_idx] == 0.0` and `best < threshold + 0.35`).
- Multi-faculty aggregation (`type="multi"`): When no faculty is named and no faculty context is used, `Retriever` inspects the top 40 entries within `best - AMBIGUITY_MARGIN` (`0.03`) having lexical overlap `>= entry_lex[best_idx]`. If a general entry is in that band, it wins alone; otherwise, one entry of the same `kind` per distinct faculty is returned.

### Special Deterministic Routes

Four query patterns bypass pure single-vector selection to prevent incomplete or hallucinated responses:

1. **Explicit worship events (`_worship_event_indices`)**: Checked before `keyword_level` so queries like `"kapan vesper?"` or `"kapan PA?"` are never dropped as `none`. Maps `"malam phd"`/`"phd"`, `"rabu malam"`, `"vesper"`, `"sabat"`/`"sabbath"`, `"pemuda advent"`/`"pa"`, and worship + `"pagi"`/`"sore"` to exact `row` entries in `Data_Worship_Dining.docx` (selecting `Jadwal Worship Asrama Putri` if `putri`/`puteri` is mentioned, otherwise `Jadwal Worship Asrama Putera`). In `engine.py`, explicit worship event queries bypass the LLM and return verbatim extractive text.
2. **Full worship schedule (`_worship_schedule_indices`)**: Queries mentioning `worship`/`ibadah`/`kebaktian` without a specific day or event return the complete section(s) from `Data_Worship_Dining.docx` (men's dorm, women's dorm, or both when unspecified) rather than a single row.
3. **Multiple university leaders (`len(q_leaders) >= 2`)**: Queries like `"siapa pr1, pr2, dan pr3?"` dynamically synthesize a single grounded `section` entry listing every requested leader from `UNIVERSITY_LEADERS` so the LLM never invents missing names.
4. **One leader + one faculty (`len(q_leaders) == 1 and len(q_facs) == 1` with `dan`/`atau`/`,`)**: Queries like `"siapa dekan FTI dan rektor UNAI?"` return both the canonical leader `Entry` and the highest-scoring faculty `Entry` together (`type="multi"`).

---

## 8. Session Memory (`SessionState`)

`Retriever` tracks per-session conversation state in a thread-safe LRU `OrderedDict[str, SessionState]` capped at 1,000 sessions (`self._sessions_lock`). Accessing a session moves it to the end; when capacity exceeds 1,000, the least-recently-used session is evicted (`popitem(last=False)`).

```python
@dataclass
class SessionState:
    last_faculty: str | None = None   # Last discussed faculty code (e.g. "FTI")
    last_in_domain: bool = False      # Whether the prior turn stayed on UNAI topics
    answered: int = 0                 # Count of answered campus turns in this session
    last_lead_in: str | None = None   # Last extractive lead-in used (prevents repetition)
    last_opening: str | None = None   # Last opening reply (detects repeated LLM openings)
```

### Context Carryover Conditions

Faculty context is appended to the query (`f"{text} {FACULTY_NAMES[state.last_faculty]}"`) only when all five conditions hold:

1. No faculty is mentioned in the current query (`not q_facs`).
2. `state.last_faculty` is set.
3. `state.last_in_domain` is `True`.
4. The query does not contain a `UNIVERSITY_LEVEL_WORDS` marker (`unai`, `universitas`, `rektor`, `yayasan`, etc.).
5. The query is not an acronym definition request (`apa itu / apa arti / kepanjangan / singkatan` + an acronym in `ACRONYM_EXPANSIONS`, such as `OSPEK`).

### Greeting and Lead-In Rotation

- On the first answered turn (`state.answered == 0`), the application prepends `"Halo!"` (or `"Hello!"` for `lang="en"`) via `ensure_greeting()` unless the reply already starts with a greeting (`GREETING_OPEN_RE`).
- On follow-up turns (`state.answered > 0`), no greeting is prepended. In AI mode, if `repeats_opening(reply, state.last_opening)` triggers, `strip_lead_in()` removes the repeated opening sentence before validation.
- In extractive mode (`mode="ringkas"`), `pick_lead_in()` rotates through `LEAD_INS` (first turn, single entry), `LEAD_INS_MULTI` (first turn, multiple entries), or `LEAD_INS_FOLLOWUP` (follow-up turns), filtering out `state.last_lead_in`.

---

## 9. Generative Rewriting and Validation (`chatbot/generator.py`, `chatbot/engine.py`)

### Local LLM Loader and Inference (`AnswerGenerator`)

- Model repository: `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, file `qwen2.5-1.5b-instruct-q4_k_m.gguf`.
- Loader states (`generator.state`): `"idle"`, `"loading"`, `"ready"`, `"error"`, `"disabled"`.
- Background loading: `start_loading()` runs `_load()` on daemon thread `"llm-loader"`, downloading the file via `huggingface_hub.hf_hub_download()` if missing and instantiating `llama_cpp.Llama(model_path=..., n_ctx=4096, n_batch=256, n_threads=min(6, cpu_count), verbose=False)`.
- Concurrency: `generate()` acquires `self._lock` so only one `create_chat_completion()` call executes at a time.
- Stop sequence: `stop=["<|im_end|>"]`.
- Context budget: `render_context()` trims retrieved entries to `LLM_CONTEXT_CHARS = 3000` characters, stopping once remaining budget drops to `<= 300` characters.
- Sampling parameters:
  - Factual answers (`answer()`): `max_tokens=520`, `temperature=0.3`, `top_p=0.9`, `repeat_penalty=1.1`.
  - Small talk (`converse()`): `max_tokens=120`, `temperature=0.5`, `top_p=0.9`, `repeat_penalty=1.1`.

### System Prompts (`chatbot/config.py`)

| Prompt Constant | Used For | Key Constraints |
|---|---|---|
| `SYSTEM_PROMPT` | Campus document answers (`_answer_from_entries`) | Polite campus staff tone; direct answer without opening greeting (app adds it); match query language (`id` or `en` only); `- ` bullet lists for lists/steps; strictly context-only facts, numbers, names, degrees, URLs; never expand unstated acronyms; no `"KONTEKS"`, no filenames, no em dashes, no emojis. |
| `NEWS_SYSTEM_PROMPT` | Official news summaries (`_answer_news`) | Max 4 sentences, prose paragraph (no copied `Judul`/`Tanggal`/`Ringkasan`/`Tautan` labels), include publication dates and links from list, exact entity names, no new facts, no emojis. |
| `WEB_SYSTEM_PROMPT` | Official site fallback (`_answer_web`) | Max 4 sentences, context-only facts, attribute to official UNAI site when needed, no `"KONTEKS"`, no emojis. |
| `SMALLTALK_SYSTEM_PROMPT` | Greetings, thanks, farewells, help (`_small_talk`) | Max 2 sentences in user's language, offer help on UNAI topics, invent no campus facts, no emojis. |

### Post-Generation Cleanup and Validation

Before validation, `clean_reply()` strips outer backticks, removes template tokens (`<|im_`, `</s>`, `[/INST]`, `<<SYS>>`, `KONTEKS:`), strips prefixes (`Jawaban:`, `Answer:`, `Asisten:`, `Assistant:`), removes phrases mentioning `"konteks"`, replaces Unicode em dashes (`\u2014`) with `,` and en dashes (`\u2013`) with `-`, and normalizes whitespace.

`validate_reply(reply, source, smalltalk=False, lang="id")` delegates to `reject_reason()`, which returns the first failing reason string (logged to stdout when `verbose=True`) or `None` on pass. Checks run in this order:

1. **Minimum length**: rejects empty replies or `len(reply) < 8`.
2. **Optional max length**: if `MAX_REPLY_CHARS > 0` (default `0`, unlimited), rejects `len(reply) > MAX_REPLY_CHARS`.
3. **Template leaks**: rejects matches against `TEMPLATE_LEAK_RE`.
4. **Prompt leakage**: rejects if `"konteks"` or `"context"` appears in `normalize(reply)`.
5. **Language match (`_matches_language`)**:
   - For `lang == "en"`: requires `en_hits >= 1` and `id_hits <= en_hits`.
   - For `lang == "id"`: requires `en_hits <= id_hits + 1`.
6. **Number grounding (`_numbers_offender`)**: strips list markers (`1.`, `2)`, `-`, `*`, `•`) via `LIST_MARKER_RE`, then verifies every remaining number against `source` using canonical digits (`_canonical_number`, stripping `.`, `,`, and leading zeros so `1.500` equals `1500`).
7. **URL grounding (`_urls_offender`)**: verifies every `http(s)://...` URL in the reply exists verbatim (modulo trailing punctuation and `/`) in `source`.
8. **Acronym expansion grounding (`_expansion_offender`)**: catches four expansion forms (`ACR (Full Name)`, `Full Name (ACR)`, `ACR adalah singkatan dari ...`, `singkatan dari ACR adalah ...`). Allows expansions listed in `ACRONYM_EXPANSIONS` (currently `OSPEK`), `KNOWN_EXPANSION_NAMES`, or present in `source`. Rejects guessed expansions.
9. **Academic entity grounding (`_entities_offender`)**: runs after `strip_lead_in(reply)` so opening phrases are ignored:
   - Blocks 18 known hallucinated names in `FORBIDDEN_ENTITIES` (e.g., `"fakultas ilmu komputer"`, `"fakultas ekonomi dan bisnis"`, `"prodi pariwisata"`) unless present in `source`.
   - Blocks 25 capitalized standalone non-UNAI program heads (`NON_UNAI_PROGRAM_HEADS`, e.g., `Pariwisata`, `Hukum`, `Kedokteran`) unless present in `source`.
   - Extracts Indonesian and English faculty mentions (`FACULTY_MENTION_RE` and trailing form `FACULTY_MENTION_TRAILING_RE` like `"Technology Information Faculty"`), study program mentions (`PROGRAM_MENTION_RE`), and degree mentions (`DEGREE_MENTION_RE`, `S1`/`S2`/`S3`/`D3`/`D4`/`D-III`/`D-IV`/`Profesi`). Stop-words (`_ENTITY_STOP_WORDS`, Indonesian + English) terminate entity captures cleanly. Every extracted faculty must be consumed by `FACULTY_SUFFIXES` (derived from `FACULTY_NAMES`, `FACULTY_NAMES_EN`, `FACULTY_EN_EXTRA`, and strong aliases) or appear in `source`; every extracted program must be consumed by `PROGRAM_NAMES` (`UNAI_PROGRAMS` + `PROGRAM_ALIASES`).
10. **Speculative hedging (`RISKY_PHRASES`)**: rejects 11 hedging/approximation phrases (`"biasanya"`, `"umumnya"`, `"kemungkinan"`, `"diperkirakan"`, `"kira kira"`, `"lebih dari"`, `"kurang lebih"`, `"atau sebaliknya"`, `"sebaliknya"`, `"dan sebagainya"`, `"dan lain lain"`) unless the exact phrase appears in `source`.

---

## 10. Live News and Official Web Fallback (`chatbot/websearch.py`)

`NewsSearch` uses Python's standard library (`urllib.request`, `xml.etree.ElementTree`, `json`, `gzip`) with zero extra dependencies and restricts all accepted links to `NEWS_SEARCH_DOMAINS = ("unai.edu", "news.unai.edu")`.

### News Routing (`is_news_query`)

A query routes directly to `_answer_news()` (skipping `data/`) when:

- It is not an off-topic news query (`OFFTOPIC_NEWS_RE` without `CAMPUS_RE`), and
- Either `STRONG_NEWS_RE` (`berita`, `kabar`, `pengumuman`, `news`) matches, or `GENERIC_NEWS_RE` (`apa yang baru`, `info terbaru`, `what's new`, `latest news`, etc.) matches and `SPECIFIC_TOPIC_RE` (academic/campus static topics like `akreditasi`, `dekan`, `biaya`, `wisuda`, `asrama`) does not match.

### News Fetch and Search Flow

1. `fetch()` polls two RSS feeds (`https://news.unai.edu/category/berita/feed/`, `https://news.unai.edu/feed/`), strips HTML and WordPress footers (`WP_FOOTER_RE`), skips magazine index entries (`Edisi N`) and `"news & views"` category items, formats dates in WIB (`UTC+7`) with Indonesian month names, truncates summaries to `NEWS_SUMMARY_CHARS = 240`, deduplicates by link, and sorts newest first.
2. In-memory caching: feed results cache for `NEWS_CACHE_TTL = 600` seconds; failed fetches back off for `NEWS_FAILURE_TTL = 60` seconds. HTTP reads cap at 2,000,000 bytes with `NEWS_TIMEOUT = 12` seconds.
3. `search(query)` extracts non-stopword keywords (`len >= 3`, excluding `NEWS_STOPWORDS`). Without keywords, it returns the latest cached RSS items. With keywords, it scores cached RSS items by keyword hit count + recency; if none match, it queries `https://news.unai.edu/wp-json/wp/v2/posts?search=...` (`_search_site`, also cached for 600 s).

### Official Website Fallback (`search_web`)

Invoked by `engine.py` only when `Retriever.retrieve()` returns `not_found`:

1. Shortcut: if keywords are solely `{"website", "situs"}`, immediately returns `NewsItem("Website Resmi UNAI", "https://unai.edu", ...)`.
2. Checks `_official_cache` (TTL `600` s for hits, `60` s for misses/failures).
3. Queries `https://www.unai.edu/wp-json/wp/v2/search` (`WEB_FALLBACK_TIMEOUT = 8` s) using progressive query narrowing: first 4 keywords, then 2, then 1 (`for count in (4, 2, 1)`).
4. Filters out non-UNAI domains, binary asset URLs (`.pdf`, `.jpg`, `.jpeg`, `.png`, `.zip`), and `BLOCKED_TITLES` (`"hak cipta"`, `"privasi"`, `"merek dagang"`). Prioritizes WordPress subtypes: `page` (0) -> `post` (1) -> `wprss_feed_item` (2) -> `avada_portfolio` (3).
5. Fetches full detail REST payloads (`_links.self[0].href`) for the top 2 candidates to extract a keyword-centered excerpt (`_relevant_excerpt`).
6. Applies `_filter_results()`: requires `min(2, len(words))` keyword hits, enforces program-term consistency (`PROGRAM_TERMS`), and for contact queries requires the title/link to match `CONTACT_PAGE_RE`.
7. If `www.unai.edu` yields no surviving items, falls back to `_search_site()` on `news.unai.edu` with the same `_filter_results()` filter.

For both news and web AI replies, if the validated LLM output omits all item links, `engine.py` appends `\nSelengkapnya: {items[0].link}`.

---

## 11. Flask Server and HTTP API (`chatbot/app.py`)

`chatbot/app.py` mounts `web/` as Flask's static folder at root (`static_url_path=""`) and instantiates one module-level `bot = UNAIChatbot()`.

When executed directly, it runs `app.run(host="127.0.0.1", port=PORT, debug=False, threaded=True)` (default `PORT = 8000`).

### Response Headers

An `@app.after_request` hook adds to every response:

- `Access-Control-Allow-Origin: *`
- `Access-Control-Allow-Headers: Content-Type`
- `Access-Control-Allow-Methods: GET, POST, OPTIONS`
- `Cache-Control: no-store` on all `/api/*` paths (prevents browsers from caching stale `loading` states from `/api/status`).

### Endpoints

#### `GET /`

Serves `web/unai_virtual.html`. Static files (`style.css`, `script.js`, `Image/*`) are served directly at `/style.css`, `/script.js`, and `/Image/...`.

#### `GET /api/health` and `GET /api/status`

Both routes return `jsonify(bot.status())` with HTTP `200`:

```json
{
  "status": "ok",
  "greeting": "Halo! Saya Chatbot UNAI. ...",
  "entries": 1776,
  "files": [
    "Data_Asrama_UNAI.docx",
    "Data_Biaya_Kuliah_UNAI.docx"
  ],
  "generator": {
    "state": "ready",
    "model": "qwen2.5-1.5b-instruct-q4_k_m.gguf",
    "error": null
  }
}
```

Possible `generator.state` values: `"idle"`, `"loading"`, `"ready"`, `"error"`, `"disabled"`.

#### `POST /api/chat` (and `OPTIONS /api/chat`)

`OPTIONS` returns HTTP `204` with an empty body.

Request JSON body:

| Field | Type | Required | Notes |
|---|---|---|---|
| `message` | `string` | Yes | Trimmed and truncated to 500 characters |
| `session_id` | `string` | No | Falls back to `request.remote_addr` or `"web"` |

Success response (`200 OK`):

```json
{
  "reply": "Halo! Dekan Fakultas Teknologi Informasi adalah ...",
  "type": "answer",
  "score": 1.83,
  "sources": ["Data_Fakultas_Teknologi_Informasi.docx"],
  "mode": "ai",
  "model": "qwen2.5-1.5b-instruct-q4_k_m.gguf"
}
```

| Field | Type | Possible Values |
|---|---|---|
| `reply` | `string` | Markdown-formatted answer text (`**bold**`, `- ` bullets, URLs) |
| `type` | `string` | `"answer"`, `"multi"`, `"smalltalk"`, `"news"`, `"web"`, `"not_found"`, `"reject"`, `"empty"`, or `"error"` (HTTP 500 only) |
| `score` | `float` | Retrieval score rounded to 4 decimal places (`1.0` for smalltalk/news/web/worship-event/multi-leader; `0.0` for empty/early rejects) |
| `sources` | `list[str]` | Source `.docx` filenames, `"kode: pimpinan UNAI"`, or web hostnames (`news.unai.edu`, `www.unai.edu`) |
| `mode` | `string` | `"ai"` (validated Qwen output) or `"ringkas"` (extractive / canned fallback) |
| `model` | `string \| null` | GGUF filename when `mode == "ai"`, `null` when `mode == "ringkas"` |

Error response (`500 Internal Server Error`, unhandled exception inside `bot.ask()`):

```json
{
  "reply": "Maaf, terjadi kesalahan saat memproses pertanyaan Anda.",
  "type": "error",
  "error": "<exception string>"
}
```

---

## 12. CLI and Python Library Interfaces

### Terminal Client (`chatbot/unai_bot.py`)

Run `python chatbot/unai_bot.py` or `python -m chatbot.unai_bot`. Uses a fixed `session_id="cli"`, strips `**` bold markers via `plain()` while preserving bullet lines, and exits on `exit`, `quit`, `keluar`, `Ctrl+C`, or `EOF`.

### Python Package (`chatbot/__init__.py`)

Exports `UNAIChatbot` and `BotReply`:

```python
from pathlib import Path
from chatbot import UNAIChatbot, BotReply

bot = UNAIChatbot(
    data_dir=Path("data"),
    load_model=True,     # False skips background GGUF loading
    verbose=False,       # Silences stdout progress and validation warnings
)
reply: BotReply = bot.ask("What faculties does UNAI have?", session_id="user-42")
payload: dict = reply.to_dict()
```

---

## 13. Web Frontend Architecture (`web/`)

`web/` is a standalone single-page prototype of the `unai.edu` website ("Tentang Kami") built to host and demonstrate the floating chat widget. It uses vanilla HTML, CSS, and JavaScript with no build step or third-party JS dependencies.

### Page Structure (`web/unai_virtual.html`)

- Prototype `unai.edu` "Tentang Kami" page: top utility bar (with `.search` input), sticky header and responsive mobile menu (`#menuToggle`, `#mainNav`), hero banner, About + YouTube video embed (`#videoBox`, video ID `g2rkUgrgJ8M`), collapsible sidebar accordion + UNAI history, static campus statistics ("Dalam Angka"), Google Maps iframe, and footer.
- Floating bottom-left controls: "Hubungi Kami" anchor (`.float-chat`) and the chat launcher button (`#aiOpen`, `aria-controls="aiBox"`).
- Chat widget (`#aiBox`): header with close button (`#aiClose`), scrollable message log (`#aiBody`, `role="log"`, `aria-live="polite"`) containing the inline suggestion chip container (`#aiSuggest`), live backend status bar (`#aiStatus`, `role="status"`), and input form (`#aiForm`) with text field (`#aiText`, `maxlength="500"`), voice button (`#aiMic`), and send button (`#aiSend`).

### Client Logic (`web/script.js`)

- API URL resolution: uses relative paths (`AI_BASE = ""`) when served from `http:` on port `8000`; otherwise targets `http://127.0.0.1:8000` so static previews (`file://` or Live Server) still reach Flask.
- Session persistence: generates a random base-36 `aiSession` ID once per tab and stores it in `sessionStorage` under key `"unaiSession"`, degrading to in-memory storage if `sessionStorage` is blocked.
- XSS-safe Markdown rendering (`formatInline`, `formatReply`): HTML-escapes `&`, `<`, and `>` first, then converts `**bold**` to `<strong>` and `https?://...` URLs to `<a target="_blank" rel="noopener noreferrer">`. Groups `-`, `*`, and `•` lines into `<ul><li>`, merges indented sub-bullets into the preceding `<li>`, turns standalone bold headings (`**Title**`) into `<p class="ai-head">`, and joins normal lines into `<p>` blocks. User messages use `textContent` directly.
- Source and mode metadata (`metaFor`): renders a subtitle beneath bot bubbles distinguishing AI vs extractive mode across `answer`/`multi`, `news`, and `web` types, and formats `.docx` filenames by stripping `.docx` and replacing underscores with spaces.
- Status polling: polls `GET /api/status` (`cache: "no-store"`) on startup and whenever the widget opens. Continues polling every 4,000 ms while `statusState === "loading"`, then stops once `ready` or `offline`.
- Error recovery: failed requests display an error bubble with a "Coba lagi" (`ai-retry`) button that re-invokes `ask(question, { retry: true })` without duplicating the user bubble.
- Topbar search bridge: pressing `Enter` in `.search` opens the chat widget and submits the query.
- Voice input: uses `window.SpeechRecognition || window.webkitSpeechRecognition` (`lang = "id-ID"`, `continuous = false`, `interimResults = true`, `maxAlternatives = 1`). Requires `window.isSecureContext` (`https://` or `http://127.0.0.1`). Auto-submits final transcripts on `end` and surfaces notices for `not-allowed`, `no-speech`, `network`, and `audio-capture` errors.
- Keyboard and accessibility: `Escape` closes `#aiBox` and returns focus to `#aiOpen`; `#aiOpen` focuses `#aiText` on open; the YouTube embed degrades to a linked thumbnail when loaded via `file://` or on player error.

### Styling (`web/style.css`)

- CSS custom properties define light mode (`--blue`, `--blue-dark`, `--cyan`, `--bg`, `--text`, `--soft`, `--line`) with automatic `@media (prefers-color-scheme: dark)` overrides.
- Responsive breakpoints at `max-width: 820px`, `620px`, `360px`, and `max-height: 700px`.
- Respects `@media (prefers-reduced-motion: reduce)` by disabling status-dot pulse, typing-dot blink, and microphone pulse animations.

---

## 14. Configuration Reference (`chatbot/config.py`)

### Environment Variables (All 18)

| Variable | Defined In | Default | Purpose |
|---|---|---|---|
| `PORT` | `app.py` | `8000` | Flask TCP port on `127.0.0.1` |
| `UNAI_DATA_DIR` | `config.py` | `<project>/data` | Path to `.docx` corpus folder |
| `UNAI_MODEL_DIR` | `config.py` | `chatbot/.models` | Directory for downloaded GGUF files |
| `UNAI_BOT_MODEL` | `config.py` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Hugging Face BERT encoder model ID |
| `UNAI_LLM_REPO` | `config.py` | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` | Hugging Face repo for GGUF download |
| `UNAI_LLM_FILE` | `config.py` | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | GGUF filename |
| `UNAI_LLM_PATH` | `config.py` | `<UNAI_MODEL_DIR>/<UNAI_LLM_FILE>` | Explicit local path to GGUF file |
| `UNAI_LLM_DISABLE` | `config.py` | `""` | Truthy (`1`, `true`, `ya`, `yes`) disables LLM |
| `UNAI_LLM_CTX` | `config.py` | `4096` | `llama.cpp` context window (`n_ctx`) |
| `UNAI_LLM_BATCH` | `config.py` | `256` | `llama.cpp` prompt batch size (`n_batch`) |
| `UNAI_LLM_THREADS` | `config.py` | `min(6, os.cpu_count() or 4)` | `llama.cpp` CPU threads (`n_threads`) |
| `UNAI_LLM_MAX_TOKENS` | `config.py` | `520` | Max generated tokens for factual answers |
| `UNAI_MAX_REPLY_CHARS` | `config.py` | `0` | Hard validator character cap (`0` = unlimited) |
| `UNAI_LLM_SMALLTALK_TOKENS` | `config.py` | `120` | Max generated tokens for small talk |
| `UNAI_LLM_TEMPERATURE` | `config.py` | `0.3` | Sampling temperature for factual answers |
| `UNAI_LLM_TOP_P` | `config.py` | `0.9` | Nucleus sampling `top_p` |
| `UNAI_LLM_REPEAT_PENALTY` | `config.py` | `1.1` | Repetition penalty |
| `UNAI_LLM_CONTEXT_CHARS` | `config.py` | `3000` | Max character budget for retrieved context |

### Retrieval Scoring Constants (All 20)

| Constant | Default | Effect |
|---|---|---|
| `ANSWER_THRESHOLD` | `0.50` | Minimum score for `strong` or in-domain follow-up queries |
| `WEAK_THRESHOLD` | `0.64` | Minimum score for `weak` queries without prior in-domain turn |
| `AMBIGUITY_MARGIN` | `0.03` | Score band for cross-faculty `multi` answers |
| `LEXICAL_WEIGHT` | `0.50` | Weight of lexical topic coverage added to cosine similarity |
| `FACULTY_BOOST` | `0.09` | Boost for entries matching the queried or session faculty |
| `GENERAL_PENALTY` | `0.09` | Penalty on general entries when a specific faculty is queried |
| `FACULTY_MISMATCH` | `0.035` | Key-level penalty on faculty-named keys when no faculty is queried |
| `UNIVERSITY_BOOST` | `0.07` | Boost for general entries on university-level queries |
| `UNIVERSITY_ATTR_BOOST` | `0.15` | Additional boost when university-level query hits general headline attribute |
| `UNIVERSITY_FACULTY_PENALTY` | `0.05` | Penalty on faculty entries during university-level queries |
| `PROGRAM_BOOST` | `0.15` | Boost when entry heading/key matches queried study program |
| `ATTR_ROW_BOOST` | `0.16` | Boost for `row` entries matching a queried attribute |
| `ATTR_OTHER_BOOST` | `0.11` | Boost for `section`/`faq` entries matching a queried attribute |
| `ATTR_MISS_PENALTY` | `0.38` | Penalty on faculty entries missing the requested attribute |
| `HISTORY_PENALTY` | `0.13` | Penalty on history entries when history was not requested |
| `LIST_BOOST` | `0.22` | Boost for list FAQs when `LIST_QUERY_RE` matches |
| `CONTACT_FAQ_BOOST` | `0.62` | Boost for matching faculty/general contact FAQs |
| `LEADER_ROLE_BOOST` | `0.40` | Boost for entries containing the specifically queried leader's role |
| `LEADER_ROLE_PENALTY` | `0.25` | Penalty on other leader role entries when one leader is queried |
| `POINTER_ANSWER_PENALTY` | `0.30` | Penalty on entries whose text points to another section |

*(All 20 rows above match the retrieval calibration block of `chatbot/config.py`; `MAX_SEQ_LEN = 128` sits in the Model section.)*

### Network and Cache Constants

| Constant | Default | Purpose |
|---|---|---|
| `NEWS_CACHE_TTL` | `600` s | In-memory TTL for RSS feed and `news.unai.edu` WP search cache |
| `NEWS_FAILURE_TTL` | `60` s | Backoff after RSS fetch failure |
| `NEWS_TIMEOUT` | `12` s | HTTP timeout for news RSS and WP posts API |
| `NEWS_MAX_ITEMS` | `6` | Default item limit for news retrieval |
| `NEWS_SUMMARY_CHARS` | `240` | Max character length per news/web summary |
| `WEB_FALLBACK_MAX_ITEMS` | `3` | Max items returned by `search_web()` |
| `WEB_FALLBACK_TIMEOUT` | `8` s | HTTP timeout for `www.unai.edu` search and detail fetch |
| `WEB_FALLBACK_CACHE_TTL` | `600` s | Cache TTL for successful web fallback results |
| `WEB_FALLBACK_FAILURE_TTL` | `60` s | Cache TTL / backoff for failed or empty web fallback lookups |

### Lexicon and Allowlist Sizes (`chatbot/config.py`)

- `FACULTY_NAMES` / `FACULTY_NAMES_EN`: 6 faculties (`FEKON`, `FFIL`, `FTI`, `FKIP`, `FMIPA`, `FIK`)
- `UNIVERSITY_LEADERS`: 4 canonical roles (`Rektor`, `PR1`, `PR2`, `PR3`)
- `UNAI_PROGRAMS`: 18 official program names + 3 `PROGRAM_ALIASES`
- `NON_UNAI_PROGRAMS`: 28 programs + 7 `NON_UNAI_PROGRAM_PHRASES`
- `FORBIDDEN_ENTITIES`: 18 blocked hallucinated entity strings
- `OTHER_UNIVERSITIES`: 30 lowercase + 9 uppercase (`OTHER_UNIVERSITIES_UPPER`)
- `NON_CAMPUS_TOPICS`: 65 terms
- `OUT_OF_DOMAIN_EXAMPLES`: 52 reference sentences
- `STRONG_KEYWORDS`: 118 entries; `WEAK_KEYWORDS`: 93 entries
- `SYNONYMS`: 124 headwords (Indonesian + English bridges)
- `SLANG_WORDS`: 169 tokens; `SLANG_PHRASES`: 33 phrases

---

## 15. Maintaining and Extending Campus Data

### Updating Existing `.docx` Documents

1. Edit the target `.docx` file inside `data/`.
2. Structure content to match parser expectations:
   - Use Word styles `Heading 1`, `Heading 2`, or `Heading 3` for section headings (required for `Data_Fakultas_*.docx`; general docs also accept plain-text `#`, `##`, `###`).
   - Put attribute/value pairs into 2-column tables so each row is indexed both in the section and as an atomic `row` entry.
   - Format FAQ items under a heading containing `FAQ`, `Tanya Jawab`, or `Q&A`:
     ```text
     1. Berapa lama studi program Teknik Informatika?
     Variasi: berapa semester TI | lama kuliah informatika
     Jawaban: Program studi Teknik Informatika ditempuh dalam 8 semester.
     ```
   - Place draft reminders under headings named `Perlu dilengkapi` or `Hal yang Perlu Dicek` so the parser excludes them automatically.
3. Restart `chatbot/app.py`. The SHA-256 cache digest detects the content change and regenerates `chatbot/.cache/*.npy` automatically.

### Updating Leadership, Faculties, or Study Programs

- University leadership changes: update `UNIVERSITY_LEADERS` and `LEADER_NAME_FIXES` in `chatbot/config.py`.
- New study program: add the program name to `UNAI_PROGRAMS` in `chatbot/config.py` and `PROGRAM_ALIASES` in `chatbot/retrieval.py`, and remove it from `NON_UNAI_PROGRAMS` or `NON_UNAI_PROGRAM_PHRASES` if previously listed. Without updating `UNAI_PROGRAMS`, the validator rejects replies mentioning the new program.
- New faculty: register its code and names in `FACULTY_NAMES`, `FACULTY_NAMES_EN`, `FACULTY_ALIASES_STRONG`, `FACULTY_ALIASES_WEAK`, and `ENTITY_WORDS` in `chatbot/config.py`, then add a `Data_Fakultas_<Name>.docx` file to `data/`.
- Web suggestion chips: edit `SUGGESTIONS` in `web/script.js` (5 default prompts).

---

## 16. Verification, Troubleshooting, and Known Limitations

### Verification Commands

Compile-check all Python modules:

```bash
python -m compileall chatbot
```

Syntax-check frontend JavaScript (requires Node.js):

```bash
node --check web/script.js
```

Verify live server status and knowledge counts:

```bash
curl http://127.0.0.1:8000/api/status
```

Verify core routing paths via `/api/chat`:

```bash
# Local knowledge base (type: "answer")
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Siapa dekan Fakultas Teknologi Informasi?", "session_id": "verify"}'

# Live news (type: "news")
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Apa berita terbaru UNAI?", "session_id": "verify"}'

# Web fallback (type: "web")
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Kapan wisuda di UNAI?", "session_id": "verify"}'

# Off-topic guardrail (type: "reject")
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Siapa rektor ITB?", "session_id": "verify"}'
```

### Troubleshooting

| Symptom | Cause and Resolution |
|---|---|
| Browser displays `"Server chatbot belum aktif"` | `chatbot/app.py` is not running or bound to a different port. Start `python chatbot/app.py` and check `/api/status`. |
| Port 8000 conflict on startup | Set `PORT=8001` before launching `chatbot/app.py`. If serving `web/unai_virtual.html` from another origin, update `AI_BASE` in `web/script.js`. |
| Status stays `"Menyiapkan model AI..."` | First-time download of the ~1.1 GB GGUF file is in progress. Check terminal logs or `/api/status`. |
| Replies always return `mode: "ringkas"` | Inspect `generator.state` and `generator.error` in `/api/status`. If corrupted, delete `chatbot/.models/` and restart; if RAM is limited, set `UNAI_LLM_DISABLE=1`. |
| News or web fallback fails | Outbound HTTPS to `news.unai.edu` or `www.unai.edu` failed or timed out (waits 60 s before retry). Local `.docx` Q&A continues unaffected. |
| Stale answers after editing `data/*.docx` | `KnowledgeBase` loads once at startup; restart the Python server to re-parse files and rebuild `.cache/`. |
| Microphone input fails | Web Speech API requires Chrome/Edge, a secure context (`https://` or `http://127.0.0.1`), and granted microphone permission. |

### Known Limitations

- No response streaming: clients wait for full generation and validation before receiving JSON.
- Single-threaded LLM execution: `AnswerGenerator._lock` serializes `llama.cpp` inference across concurrent requests.
- Development HTTP server: `chatbot/app.py` uses Flask's built-in server on `127.0.0.1` with wildcard CORS (`*`). Production deployments need a WSGI server (such as Gunicorn or Waitress) behind a reverse proxy with restricted CORS origins.
- Closed entity validation list: new faculties, study programs, or non-obvious acronyms must be added to `chatbot/config.py` so `reject_reason()` does not reject them.
- Case-sensitive uppercase aliases: `FACULTY_ALIASES_UPPER` (`TI`, `SI`, `IT`, `NERS`) can match unrelated words if a user types in ALL CAPS.
- Small LLM constraints: Qwen2.5-1.5B can occasionally drop context or hallucinate; `reject_reason()` catches numerical, URL, entity, acronym, language, and hedging violations and falls back to extractive mode, but does not perform semantic entailment verification on free-form prose.
