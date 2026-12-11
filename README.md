# UNAI Chatbot

Local retrieval-augmented virtual assistant for Universitas Advent Indonesia (UNAI). Answers Indonesian and English campus questions from 24 official `.docx` documents, fetches live campus news from `news.unai.edu`, and falls back to `www.unai.edu` when local documents lack the answer.

Replies come from retrieved campus records, not model memory. A local multilingual BERT encoder retrieves candidate chunks, a local 4-bit Qwen2.5-1.5B GGUF model rewrites them into natural prose, and a deterministic validator checks every number, URL, acronym expansion, faculty name, and study program against the retrieved context. If validation fails or the LLM is offline, the server returns the verbatim extractive answer from `data/`.

## Table of Contents

- [Features](#features)
- [Architecture Overview](#architecture-overview)
- [System Requirements](#system-requirements)
- [Project Structure](#project-structure)
- [Installation and Build](#installation-and-build)
- [Usage](#usage)
- [Configuration](#configuration)
- [HTTP API](#http-api)
- [Updating Campus Data](#updating-campus-data)
- [Troubleshooting](#troubleshooting)
- [Known Limitations](#known-limitations)
- [Full Documentation](#full-documentation)

## Features

- Bilingual query handling in Indonesian (`id`) and English (`en`), detected from word markers rather than model guesses.
- Local hybrid retrieval combining 384-dimensional cosine similarity (`paraphrase-multilingual-MiniLM-L12-v2`) with lexical topic coverage, morphological stemming, synonym expansion, typo tolerance, and 20 calibrated thresholds, boosts, and penalties.
- Optional local 4-bit LLM rewriting via `llama-cpp-python` (`Qwen/Qwen2.5-1.5B-Instruct-GGUF`), loaded in a background daemon thread so the server answers immediately in extractive mode.
- Strict post-generation validation that rejects ungrounded numbers, fabricated URLs, guessed acronym expansions, non-UNAI faculties or study programs, speculative phrasing, template leaks, and wrong-language replies.
- Multi-turn session memory (up to 1,000 active sessions in an LRU `OrderedDict`) that tracks the last discussed faculty, domain state, and greeting rotation.
- Live official news search via `news.unai.edu` RSS feeds and WordPress REST API, plus official site search fallback on `www.unai.edu` with in-memory TTL caching.
- Three interfaces: Flask web server with a `unai.edu` website prototype and floating chat widget (`web/`), interactive terminal CLI, and importable Python package (`UNAIChatbot`, `BotReply`).
- Zero third-party LLM API keys or cloud inference calls.

## Architecture Overview

```mermaid
flowchart TD
    Q["User Query (max 500 chars)"] --> S["Slang Normalization & Language Detection"]
    S --> ST{"Small Talk?"}
    ST -- Yes --> STR["LLM Converse or Canned Reply"]
    ST -- No --> G{"Domain Guardrails"}
    G -- "Other University / Off-Topic" --> REJ["reject"]
    G -- "Non-UNAI Program" --> NF1["not_found"]
    G -- Pass --> NW{"News Query?"}
    NW -- Yes --> NEWS["news.unai.edu RSS / WP API"]
    NW -- No --> RET["Hybrid BERT + Lexical Retrieval (24 .docx files)"]
    RET -- reject --> REJ
    RET -- not_found --> WEB["www.unai.edu WP Search Fallback"]
    WEB -- Found --> GEN
    WEB -- Empty --> NF2["not_found"]
    RET -- ok --> GEN{"LLM Ready?"}
    NEWS --> GEN
    GEN -- No --> EXT["Extractive Reply (mode: ringkas)"]
    GEN -- Yes --> LLM["Qwen2.5-1.5B GGUF (llama.cpp)"]
    LLM --> VAL{"Validator Pass?"}
    VAL -- Yes --> AI["Validated Reply (mode: ai)"]
    VAL -- No --> EXT
```

Read [DOCUMENTATION.md](DOCUMENTATION.md) for the full pipeline, scoring formulas, regex rules, and module reference.

## System Requirements

### Software

| Component | Requirement | Notes |
|---|---|---|
| Python | 3.10 or newer | Tested on Python 3.12 |
| Operating system | Windows, Linux, or macOS | Commands for PowerShell and Bash are below |
| C/C++ build toolchain | Optional | Only required if no prebuilt `llama-cpp-python` wheel exists for your platform |
| Node.js | Optional | Only required for syntax checking `web/script.js` with `node --check` |

### Python Dependencies

Defined in `chatbot/requirements.txt`:

- `torch`: PyTorch runtime for BERT encoding (uses CUDA when available, otherwise CPU).
- `transformers`: Hugging Face `AutoTokenizer` and `AutoModel`.
- `huggingface_hub`: Downloads the embedding model and Qwen2.5 GGUF file on first run.
- `numpy`: Vector dot products and `.npy` embedding cache I/O.
- `python-docx`: Parses Word paragraphs, headings, lists, and tables from `data/`.
- `flask`: Serves the web UI and JSON API endpoints.
- `llama-cpp-python`: Runs local 4-bit GGUF inference via `llama.cpp`.

### Hardware

| Resource | Extractive Mode (`UNAI_LLM_DISABLE=1`) | Full AI Mode (BERT + Qwen2.5-1.5B Q4_K_M) |
|---|---|---|
| CPU | Any x86_64 or ARM64 CPU | 4+ logical cores recommended (`LLM_THREADS` defaults to `min(6, cpu_count)`) |
| RAM | 2 GB free minimum (4 GB system RAM recommended) | 4 GB free minimum (8 GB system RAM recommended) |
| GPU | Not required | Optional; CUDA accelerates BERT only (`llama.cpp` runs on CPU) |
| Disk space | ~3 GB free (venv, PyTorch CPU, BERT weights) | ~5 GB free (adds ~1.1 GB Qwen2.5 GGUF file in `chatbot/.models/`); 8+ GB if installing CUDA PyTorch |

### Network and Browser

- Internet access is required on first run to install packages and download `paraphrase-multilingual-MiniLM-L12-v2` (Hugging Face cache) and `qwen2.5-1.5b-instruct-q4_k_m.gguf` (`chatbot/.models/`).
- Runtime internet access is needed only for live news (`news.unai.edu`), web fallback (`www.unai.edu`), and the YouTube / Google Maps embeds in the web page. Local campus Q&A works offline once models are cached.
- The web UI works in any modern browser supporting Fetch API, CSS Grid, `sessionStorage`, and `prefers-color-scheme`.
- Voice input requires the Web Speech API (`SpeechRecognition` or `webkitSpeechRecognition`, supported in Chrome and Edge) over `https://` or `http://127.0.0.1` with microphone permission.

## Project Structure

```text
unai-chatbot/
├── README.md                 # Project overview, requirements, and quick start
├── DOCUMENTATION.md          # Full technical specification
├── GUIDE.md                  # Indonesian developer walkthrough guide
├── .gitignore
├── data/                     # 24 official UNAI .docx files (6 faculty, 18 general)
├── chatbot/
│   ├── __init__.py           # Exports UNAIChatbot and BotReply
│   ├── app.py                # Flask web server and HTTP API
│   ├── config.py             # Paths, env vars, thresholds, keywords, slang, prompts
│   ├── engine.py             # UNAIChatbot orchestrator and BotReply dataclass
│   ├── generator.py          # Qwen2.5 GGUF loader, language detection, reply validator
│   ├── knowledge.py          # .docx parser, SHA-256 deduplication, leader normalization
│   ├── retrieval.py          # BERT encoder, .npy cache, hybrid ranker, session state
│   ├── textutils.py          # Normalization, stemming, slang/acronym expansion, formatting
│   ├── unai_bot.py           # Interactive terminal CLI
│   ├── websearch.py          # news.unai.edu RSS/WP API and www.unai.edu search fallback
│   ├── requirements.txt      # Python dependencies
│   ├── .cache/               # Auto-generated SHA-256 keyed .npy embedding cache
│   └── .models/              # Auto-downloaded GGUF model weights
└── web/                      # Prototype of the unai.edu website hosting the chat widget
    ├── unai_virtual.html     # Prototype "Tentang Kami" page and floating chat widget markup
    ├── style.css             # Responsive light/dark styles and chat UI styles
    ├── script.js             # Chat client, status polling, Markdown renderer, voice input
    └── Image/                # Local image assets (OIP.jpg, sejarah.png, banner.jpg, Logo footer.png)
```

## Installation and Build

This project is pure Python and static HTML/CSS/JS; there is no frontend build or bundling step.

### 1. Clone the repository

```bash
git clone <repository-url>
cd unai-chatbot
```

### 2. Create a virtual environment and install dependencies

**Linux / macOS (Bash):**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r chatbot/requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r chatbot/requirements.txt --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
```

The `--extra-index-url` flag fetches prebuilt CPU wheels for `llama-cpp-python` so pip does not compile `llama.cpp` from source.

### 3. Verify the installation

```bash
python -m compileall chatbot
```

Optional JavaScript syntax check (requires Node.js):

```bash
node --check web/script.js
```

## Usage

### Web Server (Default)

Start the Flask development server:

```bash
# As a script
python chatbot/app.py

# Or as a Python module
python -m chatbot.app
```

Open `http://127.0.0.1:8000` and click the **Chatbot** button at the bottom left.

On first startup, the server downloads the BERT encoder synchronously, encodes and caches all `.docx` keys in `chatbot/.cache/`, and starts downloading and loading the Qwen2.5 GGUF model in a background thread. The UI serves extractive answers (`mode: "ringkas"`) while the model loads and switches to `mode: "ai"` automatically once ready.

### Extractive-Only Mode (No LLM)

Disable the generative model to cut RAM usage and skip the GGUF download:

**Linux / macOS:**

```bash
UNAI_LLM_DISABLE=1 python chatbot/app.py
```

**Windows (PowerShell):**

```powershell
$env:UNAI_LLM_DISABLE = "1"
python chatbot/app.py
```

### Terminal CLI

```bash
python chatbot/unai_bot.py
```

Type `exit`, `quit`, or `keluar` to stop.

### Python Library API

```python
from chatbot import UNAIChatbot

bot = UNAIChatbot(load_model=False)
reply = bot.ask("Siapa dekan FTI?", session_id="demo")

print(reply.type)     # "answer"
print(reply.mode)     # "ringkas"
print(reply.sources)  # ["Data_Fakultas_Teknologi_Informasi.docx"]
print(reply.reply)
```

## Configuration

All settings live in `chatbot/config.py` and can be overridden via environment variables. Key options:

| Variable | Default | Purpose |
|---|---|---|
| `PORT` | `8000` | Flask HTTP server port (`chatbot/app.py`) |
| `UNAI_DATA_DIR` | `<project>/data` | Directory containing `.docx` knowledge files |
| `UNAI_MODEL_DIR` | `chatbot/.models` | Directory where GGUF model files are stored |
| `UNAI_BOT_MODEL` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | Hugging Face BERT encoder ID |
| `UNAI_LLM_REPO` | `Qwen/Qwen2.5-1.5B-Instruct-GGUF` | Hugging Face repo for the GGUF model |
| `UNAI_LLM_FILE` | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | GGUF filename to download and load |
| `UNAI_LLM_DISABLE` | `""` | Set to `1`, `true`, `ya`, or `yes` to disable LLM loading |
| `UNAI_LLM_THREADS` | `min(6, cpu_count)` | CPU thread count passed to `llama.cpp` |
| `UNAI_LLM_CTX` | `4096` | LLM context window in tokens |
| `UNAI_LLM_MAX_TOKENS` | `520` | Max tokens generated per answer |

See [DOCUMENTATION.md](DOCUMENTATION.md#14-configuration-reference-chatbotconfigpy) for all 18 environment variables and all 20 retrieval scoring constants.

## HTTP API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Serves `web/unai_virtual.html` (static assets served from `web/` at root) |
| `GET` | `/api/health` | Returns server status, entry count, loaded files, and LLM loader state |
| `GET` | `/api/status` | Same payload as `/api/health`; polled by the web UI every 4 s while loading |
| `POST` | `/api/chat` | Accepts `{"message": "...", "session_id": "..."}` and returns a `BotReply` JSON object |

Example request:

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "Siapa dekan FTI?", "session_id": "test-1"}'
```

Example response (extractive mode):

```json
{
  "reply": "Halo! Baik, ini informasinya:\n\n**Fakultas Teknologi Informasi**\n- **Dekan:** ...",
  "type": "answer",
  "score": 1.83,
  "sources": ["Data_Fakultas_Teknologi_Informasi.docx"],
  "mode": "ringkas",
  "model": null
}
```

When `mode` is `"ai"`, `model` contains the loaded GGUF filename (for example `"qwen2.5-1.5b-instruct-q4_k_m.gguf"`).

## Updating Campus Data

1. Edit or add `.docx` files inside `data/`.
2. Use Word `Heading 1`, `Heading 2`, or `Heading 3` styles for section titles (general docs also recognize Markdown `#` to `###` headings; faculty docs whose title starts with `Data Fakultas` require Word Heading styles).
3. Use 2-column tables for key-value attributes and numbered Q&A blocks (`1. Question`, optional `Variasi: alt 1 | alt 2`, `Jawaban: ...`) for FAQs.
4. Restart the server. `Retriever` hashes the model ID and all keys with SHA-256 and automatically rebuilds `chatbot/.cache/*.npy` whenever document content changes.

Note: Rector and Vice Rector names are maintained in `UNIVERSITY_LEADERS` and `LEADER_NAME_FIXES` in `chatbot/config.py` to enforce one canonical spelling across all entries.

## Troubleshooting

| Symptom | Fix |
|---|---|
| Port 8000 already in use | Set `PORT=8001` before starting `chatbot/app.py`. If opening `web/unai_virtual.html` directly instead of via Flask, update `AI_BASE` in `web/script.js` (hardcoded to port `8000`). |
| `"Server chatbot belum aktif"` in browser | Start `python chatbot/app.py` and verify `http://127.0.0.1:8000/api/status`. |
| Stuck in extractive mode (`mode: "ringkas"`) | Inspect `generator.state` and `generator.error` at `/api/status`. If the GGUF download was interrupted or corrupted, delete `chatbot/.models/` and restart. If RAM is insufficient, run with `UNAI_LLM_DISABLE=1`. |
| News or web fallback fails | Check outbound HTTPS access to `news.unai.edu` and `www.unai.edu`. Local document Q&A continues working without internet. |
| Microphone button reports an error | Open the page over `http://127.0.0.1:8000` or `https://` in a Chromium-based browser and grant microphone access. |

## Known Limitations

- Answers return as a single JSON response after generation and validation finish; token streaming is not supported.
- `AnswerGenerator` serializes `llama.cpp` inference behind a `threading.Lock`, so concurrent AI requests queue one at a time.
- `chatbot/app.py` runs Flask's development server bound to `127.0.0.1` with `Access-Control-Allow-Origin: *`. Production deployments need a WSGI server and a restricted CORS policy.
- Adding a new faculty or study program requires updating `FACULTY_NAMES`, aliases, and `UNAI_PROGRAMS` in `chatbot/config.py`; otherwise the validator rejects the new name as hallucinated.
- `FACULTY_ALIASES_UPPER` (`TI`, `SI`, `IT`, `NERS`) matches exact uppercase words, so all-caps user messages can trigger false faculty matches.

## Full Documentation

- [DOCUMENTATION.md](DOCUMENTATION.md): full technical specification covering every module, data structure, retrieval rule, prompt, validator check, API contract, and configuration option.
- [GUIDE.md](GUIDE.md): practical Indonesian walkthrough guide with code excerpts and data editing instructions.
