"""Text normalization and Word document block helpers."""

from __future__ import annotations

import re

from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

try:  # package mode (python -m chatbot.app)
    from .config import (
        FACULTY_ALIASES_STRONG,
        FACULTY_ALIASES_UPPER,
        FACULTY_ALIASES_WEAK,
        FACULTY_NAMES,
        SLANG_PHRASES,
        SLANG_WORDS,
    )
except ImportError:  # script mode (python chatbot/app.py)
    from config import (
        FACULTY_ALIASES_STRONG,
        FACULTY_ALIASES_UPPER,
        FACULTY_ALIASES_WEAK,
        FACULTY_NAMES,
        SLANG_PHRASES,
        SLANG_WORDS,
    )

UNAI_RE = re.compile(r"\bunai\b", re.IGNORECASE)

_SLANG_TOKENS = sorted(SLANG_WORDS, key=len, reverse=True)
_SLANG_WORD_RE = re.compile(
    r"\b(" + "|".join(re.escape(token) for token in _SLANG_TOKENS) + r")\b",
    re.IGNORECASE,
)
_SLANG_PHRASES = sorted(SLANG_PHRASES.items(), key=lambda item: len(item[0]), reverse=True)


def normalize(text: str) -> str:
    text = text.lower().replace("&", " dan ")
    text = re.sub(r"[^0-9a-z]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_numbering(text: str) -> str:
    return re.sub(r"^\d+(\.\d+)*\.?\s*", "", text).strip()


def clean(text: str) -> str:
    text = text.replace("\xa0", " ")
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def contains_phrase(norm_text: str, phrase: str) -> bool:
    return f" {phrase} " in f" {norm_text} "


# strip cross-references like "(lihat bagian 9)" because the llm only sees retrieved chunks
SECTION_POINTER_RE = re.compile(
    r"\s*\((?:lihat|selengkapnya|rincian)?\s*(?:di\s+)?bagian\s+[\d\-\u2013,\s]+\)"
    r"|\s*(?:rincian|selengkapnya|lihat)\s+(?:ada\s+)?di\s+bagian\s+[\d\-\u2013,\s]+\.?",
    re.IGNORECASE,
)


def strip_section_pointers(text: str) -> str:
    """remove 'bagian x' cross-references so answers stand on their own"""
    cleaned = SECTION_POINTER_RE.sub("", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s+([.,;:])", r"\1", cleaned)
    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    return cleaned.strip()


# table rows in "label: value" form; short labels without trailing punctuation avoid matching prose
ROW_LINE_RE = re.compile(r"^([A-Za-z0-9][^:]{0,60}?):\s*(\S.*)$")
BULLET_LINE_RE = re.compile(r"^[-*•]\s+")
HEADING_LINE_RE = re.compile(r"^\*\*.+\*\*$")


def normalize_bullets(text: str) -> str:
    """standardize bullet markers to '- ' without altering prose"""
    return "\n".join(
        BULLET_LINE_RE.sub("- ", line) if BULLET_LINE_RE.match(line.strip()) else line
        for line in text.split("\n")
    )


def to_bullets(text: str) -> str:
    """format table-row 'label: value' lines as '- **label:** value' bullets"""
    out: list[str] = []
    for raw in text.split("\n"):
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped:
            out.append("")
            continue
        if BULLET_LINE_RE.match(stripped) or HEADING_LINE_RE.match(stripped):
            if BULLET_LINE_RE.match(stripped):
                out.append(BULLET_LINE_RE.sub("- ", line))
            else:
                out.append(line)
            continue
        if stripped.startswith(("   -", "\t-")):
            out.append(line)
            continue
        match = ROW_LINE_RE.match(stripped)
        if match:
            label, value = match.group(1).strip(), match.group(2).strip()
            # reject non-attribute prefixes such as url schemes ("https:") or prose
            looks_like_attribute = (
                len(label) <= 40
                and not label.endswith((".", "?", "!", ","))
                and not re.search(r"\bhttps?$", label, re.IGNORECASE)
                and value[:1] not in ("/",)
            )
            if looks_like_attribute:
                out.append(f"- **{label}:** {value}")
                continue
        out.append(line)
    return "\n".join(out)


def expand_acronyms(text: str) -> str:
    """expand campus acronyms before encoding since bert does not know local abbreviations"""
    text = UNAI_RE.sub("Universitas Advent Indonesia", text)
    for code, name in FACULTY_NAMES.items():
        text = re.sub(rf"\b{code}\b", name, text)
    return text


def expand_slang(text: str) -> str:
    """normalize indonesian slang on user queries only, leaving corpus text intact"""
    if not text:
        return text
    out = text
    for phrase, replacement in _SLANG_PHRASES:
        out = re.sub(
            rf"(?<!\w){re.escape(phrase)}(?!\w)",
            replacement,
            out,
            flags=re.IGNORECASE,
        )
    return _SLANG_WORD_RE.sub(lambda match: SLANG_WORDS[match.group(1).lower()], out)


def token_variants(token: str) -> set[str]:
    """generate basic indonesian root variants (e.g. dekannya -> dekan, mendaftar -> daftar)"""
    variants = {token}
    for suffix in ("nya", "kah", "lah", "pun"):
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            variants.add(token[: -len(suffix)])
    for base in list(variants):
        for prefix in ("meng", "mem", "men", "peng", "pem", "pen", "ber", "per", "me", "pe", "di", "ter"):
            if base.startswith(prefix) and len(base) - len(prefix) >= 4:
                variants.add(base[len(prefix):])
                break
    for base in list(variants):
        for suffix in ("kan", "an"):
            if base.endswith(suffix) and len(base) - len(suffix) >= 4:
                variants.add(base[: -len(suffix)])
                break
    return variants


def iter_blocks(doc):
    """yield paragraph and table blocks in document order"""
    for child in doc.element.body.iterchildren():
        if child.tag == qn("w:p"):
            yield Paragraph(child, doc)
        elif child.tag == qn("w:tbl"):
            yield Table(child, doc)


def style_name(paragraph: Paragraph) -> str:
    try:
        return paragraph.style.name if paragraph.style is not None else ""
    except Exception:  # missing or malformed style
        return ""


def table_rows(table: Table) -> list[tuple[str, str]]:
    rows = []
    for row in table.rows:
        cells: list[str] = []
        for cell in row.cells:
            text = clean(cell.text)
            if not cells or cells[-1] != text:  # merged cells repeat their text
                cells.append(text)
        if len(cells) >= 2 and cells[0]:
            rows.append((cells[0], "\n".join(cells[1:])))
        elif len(cells) == 1 and cells[0]:
            rows.append(("", cells[0]))
    return rows


def detect_faculties(text: str, include_weak: bool = True) -> set[str]:
    """detect faculties mentioned in text, matching longest aliases first"""
    norm = f" {normalize(text)} "
    found: set[str] = set()
    alias_list: list[tuple[str, str]] = []
    for code, aliases in FACULTY_ALIASES_STRONG.items():
        alias_list += [(a, code) for a in aliases]
    if include_weak:
        for code, aliases in FACULTY_ALIASES_WEAK.items():
            alias_list += [(a, code) for a in aliases]
    for alias, code in sorted(alias_list, key=lambda x: -len(x[0])):
        if f" {alias} " in norm:
            found.add(code)
            norm = norm.replace(f" {alias} ", " # ")  # prevent sub-phrase overlap
    for code, aliases in FACULTY_ALIASES_UPPER.items():
        for alias in aliases:
            if re.search(rf"\b{alias}\b", text):
                found.add(code)
    return found


def faculty_from_title(title: str) -> str | None:
    norm = normalize(title)
    for code, name in FACULTY_NAMES.items():
        if normalize(name) in norm:
            return code
    return None
