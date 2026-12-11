"""Parse Word documents in data/ into knowledge entries."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph

try:  # package mode
    from .config import (
        FACULTY_NAMES,
        INTERNAL_NOTE_RE,
        LEADER_NAME_FIXES,
        REDUNDANT_ROW_KEYS,
        SKIPPED_HEADINGS,
        SKIPPED_ROW_KEYS,
        UNIVERSITY_LEADERS,
    )
    from .textutils import (
        clean,
        faculty_from_title,
        iter_blocks,
        normalize,
        strip_numbering,
        strip_section_pointers,
        style_name,
        table_rows,
    )
except ImportError:  # script mode
    from config import (
        FACULTY_NAMES,
        INTERNAL_NOTE_RE,
        LEADER_NAME_FIXES,
        REDUNDANT_ROW_KEYS,
        SKIPPED_HEADINGS,
        SKIPPED_ROW_KEYS,
        UNIVERSITY_LEADERS,
    )
    from textutils import (
        clean,
        faculty_from_title,
        iter_blocks,
        normalize,
        strip_numbering,
        strip_section_pointers,
        style_name,
        table_rows,
    )

HEADING_RE = re.compile(r"^Heading\s+(\d+)$", re.IGNORECASE)
MARKDOWN_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*#*$")
FAQ_QUESTION_RE = re.compile(r"^\d{1,3}\.\s+(\S.*)$")
FAQ_VARIASI_RE = re.compile(r"^variasi\s*:\s*(.*)$", re.IGNORECASE)
FAQ_JAWABAN_RE = re.compile(r"^jawaban\s*:\s*(.*)$", re.IGNORECASE)
NOTE_LINE_RE = re.compile(r"^(catatan|sumber|source|sources|citation)\s*:", re.IGNORECASE)
SOURCE_LINE_RE = re.compile(r"^(sumber|source|citation)\s*:", re.IGNORECASE)
RULE_LINE_RE = re.compile(r"^[-=_*]{3,}$")
FAQ_TITLE_HINTS = ("faq", "tanya jawab", "q&a")
COVER_PREFIXES = ("data persiapan untuk", "dokumen ini berisi")

# sentences pointing to another section, e.g. "daftar program studi ada di bagian 2."
POINTER_SENTENCE_RE = re.compile(r"[^.\n]*\bbagian\s+(\d+)\b[^.\n]*\.?", re.IGNORECASE)
MAX_POINTER_BODY = 1200


def resolve_section_pointers(text: str, bodies: dict[int, str]) -> str:
    """inline referenced 'bagian n' bodies, or drop unresolved pointers so the llm does not guess"""
    def replace(match: re.Match) -> str:
        body = bodies.get(int(match.group(1)), "")
        if not body:
            return ""
        if len(body) > MAX_POINTER_BODY:
            body = body[:MAX_POINTER_BODY].rsplit("\n", 1)[0]
        return f"\n{body}"

    resolved = POINTER_SENTENCE_RE.sub(replace, text)
    resolved = re.sub(r"[ \t]+", " ", resolved)
    resolved = re.sub(r"\n{3,}", "\n\n", resolved)
    return resolved.strip(" .")


@dataclass
class Entry:
    """single knowledge chunk that can be retrieved and returned"""

    kind: str                      # "faq" | "section" | "row"
    answer: str                    # verbatim grounded text from data/
    keys: list[str]                # search keys embedded by bert
    source: str                    # source .docx filename
    faculty: str | None = None     # faculty code, or none for general unai info
    unavailable: bool = False      # true if marked [belum tersedia]
    heading: str = ""              # origin section title for ranking

    @property
    def label(self) -> str:
        if self.faculty:
            return FACULTY_NAMES.get(self.faculty, self.faculty)
        return "Informasi Umum UNAI"


class KnowledgeBase:
    """load and parse all .docx files in data/ into entry objects"""

    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.entries: list[Entry] = []
        self.faculty_websites: dict[str, str] = {}
        self.vocabulary: set[str] = set()
        self.files: list[str] = []
        self._seen_entry_sigs: set[tuple[str, str, str | None]] = set()

        files = sorted(p for p in self.data_dir.glob("*.docx") if not p.name.startswith("~$"))
        if not files:
            raise FileNotFoundError(f"Tidak ada file .docx di folder data: {self.data_dir}")

        seen_hashes: set[str] = set()
        for path in files:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest in seen_hashes:
                continue  # skip exact duplicate files
            seen_hashes.add(digest)
            self.files.append(path.name)
            doc = Document(str(path))
            blocks = list(iter_blocks(doc))
            if self._doc_title(blocks).lower().startswith("data fakultas"):
                self._parse_faculty_doc(path.name, blocks)
            else:
                self._parse_general_doc(path.name, blocks)

        self._add_university_leaders()

    @staticmethod
    def _fix_leader_names(text: str) -> str:
        for pattern, new in LEADER_NAME_FIXES:
            text = re.sub(pattern, new, text)
        return text

    def _add_university_leaders(self):
        """standardize leader name spellings across entries and append canonical role entries"""
        for entry in self.entries:
            entry.answer = self._fix_leader_names(entry.answer)
            entry.keys = [self._fix_leader_names(key) for key in entry.keys]

        lines = []
        for leader in UNIVERSITY_LEADERS:
            tag = f" ({leader['short']})" if leader["short"] else ""
            lines.append(f"- **{leader['role']}{tag}:** {leader['name']}")
        answer = "Pimpinan UNAI:\n" + "\n".join(lines)
        keys = ["pimpinan unai", "struktur pimpinan unai", "rektor dan wakil rektor",
                "pimpinan universitas", "siapa pimpinan unai"]
        for leader in UNIVERSITY_LEADERS:
            keys.extend(leader["aliases"])
        self._add(Entry(kind="section", answer=answer, keys=keys,
                        source="kode: pimpinan UNAI", heading="Pimpinan UNAI"))

        for leader in UNIVERSITY_LEADERS:
            single = f"{leader['role']}: {leader['name']}"
            self._add(Entry(kind="faq", answer=single,
                            keys=[f"siapa {a}" for a in leader["aliases"]],
                            source="kode: pimpinan UNAI", heading="Pimpinan UNAI"))

    @staticmethod
    def _doc_title(blocks) -> str:
        for b in blocks:
            if isinstance(b, Paragraph) and b.text.strip():
                return b.text.strip()
        return ""

    def _add(self, entry: Entry):
        entry.answer = strip_section_pointers(entry.answer.strip())
        entry.keys = [k for k in dict.fromkeys(k.strip() for k in entry.keys) if k]
        if not entry.answer or not entry.keys:
            return
        sig = (entry.kind, normalize(entry.answer), entry.faculty)
        if sig in self._seen_entry_sigs:
            return
        self._seen_entry_sigs.add(sig)
        self.entries.append(entry)

    @staticmethod
    def _is_skipped(section: dict | None) -> bool:
        current = section
        while current is not None:
            if current["title"].strip().lower() in SKIPPED_HEADINGS:
                return True
            current = current["parent"]
        return False

    def _parse_faculty_doc(self, source: str, blocks):
        title = self._doc_title(blocks)
        fac_name = re.sub(r"^data\s+", "", title, flags=re.IGNORECASE).strip()
        fac = faculty_from_title(fac_name)
        fac_label = FACULTY_NAMES.get(fac, fac_name)

        def fix_heading(text: str) -> str:
            # fix copy-paste headings where another faculty's name leaked into this doc
            for name in FACULTY_NAMES.values():
                if name in text and name != fac_label:
                    text = text.replace(name, fac_label)
            return text

        sections: list[dict] = []
        stack: list[dict] = []
        for block in blocks:
            if isinstance(block, Paragraph):
                text = clean(block.text)
                style = style_name(block)
                if not text or style == "Title":
                    continue
                heading = HEADING_RE.match(style)
                if heading and int(heading.group(1)) <= 3:
                    level = int(heading.group(1))
                    while stack and stack[-1]["level"] >= level:
                        stack.pop()
                    parent = stack[-1] if stack else None
                    section = {
                        "title": fix_heading(strip_numbering(text)),
                        "level": level,
                        "parent": parent,
                        "items": [],
                    }
                    sections.append(section)
                    stack.append(section)
                    continue
                if not stack:
                    continue  # skip cover metadata before the first heading
                stack[-1]["items"].append(("list" if "List" in style else "text", text))
            elif isinstance(block, Table) and stack:
                stack[-1]["items"].append(("table", table_rows(block)))

        for section in sections:
            if self._is_skipped(section):
                continue
            title_norm = section["title"].lower()
            if any(hint in title_norm for hint in FAQ_TITLE_HINTS):
                self._parse_faq(source, fac, fac_label, section["items"],
                                heading=section["title"])
                continue
            self._add_section(source, fac, fac_label, section)

        # combine h1 with its child sections (e.g. "visi, misi, dan tujuan") when compact
        for section in sections:
            if section["level"] != 1 or self._is_skipped(section):
                continue
            if any(hint in section["title"].lower() for hint in FAQ_TITLE_HINTS):
                continue
            children = [s for s in sections if s["parent"] is section and not self._is_skipped(s)]
            if not children:
                continue
            parts = []
            own = self._format_items(section["items"])
            if own:
                parts.append(own)
            for child in children:
                body = self._format_items(child["items"])
                if body:
                    parts.append(f"{child['title']}:\n{body}")
            if not parts:
                continue
            text = f"**{section['title']} - {fac_label}**\n" + "\n\n".join(parts)
            if len(text) <= 1800:
                self._add(Entry("section", text, [f"{section['title']} {fac_label}"],
                                source, fac, heading=section["title"]))

    def _format_items(self, items) -> str:
        lines: list[str] = []
        for kind, content in items:
            if kind == "table":
                for key, value in content:
                    if self._skip_row(key, value):
                        continue
                    value = "\n".join(
                        ln for ln in value.splitlines()
                        if ln.strip() and not SOURCE_LINE_RE.match(ln.strip())
                    )
                    if not value.strip():
                        continue
                    if "\n" in value:
                        sub = "\n".join(f"   - {v}" for v in value.splitlines())
                        lines.append(f"• {key}:\n{sub}" if key else sub)
                    else:
                        lines.append(f"• {key}: {value}" if key else f"• {value}")
            else:
                if INTERNAL_NOTE_RE.search(content):
                    continue
                lines.append(f"• {content}" if kind == "list" else content)
        return "\n".join(lines)

    @staticmethod
    def _skip_row(key: str, value: str) -> bool:
        return (key.strip().lower() in SKIPPED_ROW_KEYS
                or bool(INTERNAL_NOTE_RE.search(value)) or not value.strip())

    def _add_section(self, source, fac, fac_label, section):
        body = self._format_items(section["items"])
        if not body:
            return
        title = section["title"]
        parent = section["parent"]["title"] if section["parent"] else ""
        label = fac_label or ""
        if label and label.lower() not in title.lower():
            heading, key_title = f"{title} - {label}", f"{title} {label}"
        else:
            heading, key_title = title, title
        self._add(Entry(
            "section", f"**{heading}**\n{body}",
            [key_title, f"{parent} {key_title}".strip(), f"{key_title}\n{body}"],
            source, fac, heading=title,
        ))
        self.vocabulary.update(normalize(title).split())
        # index each table row as its own entry for precise attribute lookups
        for kind, content in section["items"]:
            if kind != "table":
                continue
            for key, value in content:
                if self._skip_row(key, value) or not key or key.lower() in REDUNDANT_ROW_KEYS:
                    continue
                row_fac = faculty_from_title(key) or fac
                if key.lower() == "website" and row_fac:
                    self.faculty_websites[row_fac] = value.split()[0]
                context = title if title.lower() != "informasi umum" else ""
                row_label = " ".join(
                    part for part in (context, FACULTY_NAMES.get(row_fac, label)) if part)
                if "\n" in value:
                    val_txt = "\n" + "\n".join(f"   - {v}" for v in value.splitlines())
                else:
                    val_txt = f" {value}"
                self._add(Entry(
                    "row", f"**{row_label or context}**\n{key}:{val_txt}",
                    [f"{key} {row_label}".strip(),
                     f"{row_label} {key}: {value}".strip()],
                    source, row_fac, heading=context or title,
                ))

    def _parse_faq(self, source, fac, fac_label, items, heading: str = "FAQ",
                   bodies: dict[int, str] | None = None):
        """parse explicit ('variasi:'/'jawaban:') and plain paragraph q&a pairs, resolving section pointers"""
        current = None

        def flush():
            if not (current and current["answer"]):
                return
            answer = current["answer"]
            if bodies:
                answer = resolve_section_pointers(answer, bodies)
            if not answer:
                return
            unavailable = "[BELUM TERSEDIA]" in answer.upper()
            self._add(Entry("faq", answer, current["questions"],
                            source, fac, unavailable, heading=heading))

        for kind, content in items:
            if kind == "table":
                continue
            text = content.strip()
            question = FAQ_QUESTION_RE.match(text)
            if question:
                flush()
                current = {"questions": [question.group(1).strip()], "answer": ""}
                continue
            if current is None:
                continue
            variasi = FAQ_VARIASI_RE.match(text)
            if variasi:
                current["questions"] += [q.strip() for q in variasi.group(1).split("|")]
                continue
            jawaban = FAQ_JAWABAN_RE.match(text)
            if jawaban:
                current["answer"] = jawaban.group(1).strip()
                continue
            if NOTE_LINE_RE.match(text):
                continue
            if not current["answer"]:
                current["answer"] = text
        flush()

    def _parse_general_doc(self, source: str, blocks):
        """parse non-faculty documents using word headings, markdown headings, or loose paragraphs"""
        doc_title = self._doc_title(blocks)
        sections: list[dict] = []
        stack: list[dict] = []
        preamble: list[tuple[str, str]] = []

        for block in blocks:
            if isinstance(block, Table):
                rows = table_rows(block)
                target = stack[-1]["items"] if stack else preamble
                if rows:
                    target.append(("table", rows))
                continue

            text = clean(block.text)
            if not text:
                continue
            if text == doc_title:
                continue
            if any(normalize(text).startswith(p) for p in COVER_PREFIXES):
                continue  # cover boilerplate, not knowledge
            if RULE_LINE_RE.match(text):
                continue

            style = style_name(block)
            level = 0
            heading_text = ""
            numbered = HEADING_RE.match(style)
            markdown = MARKDOWN_HEADING_RE.match(text)
            if numbered:
                level = min(int(numbered.group(1)), 3)
                heading_text = strip_numbering(text)
            elif markdown:
                level = len(markdown.group(1))
                heading_text = markdown.group(2)
            elif style == "Title":
                continue

            if level:
                while stack and stack[-1]["level"] >= level:
                    stack.pop()
                number_match = re.match(r"^(\d+)\.", text)
                section = {
                    "title": heading_text or text,
                    "level": level,
                    "number": int(number_match.group(1)) if number_match else None,
                    "parent": stack[-1] if stack else None,
                    "items": [],
                }
                sections.append(section)
                stack.append(section)
                continue

            target = stack[-1]["items"] if stack else preamble
            target.append(("list" if "List" in style else "text", text))

        if preamble:
            if sections:
                self._add_general_section(source, None, {"title": doc_title, "items": preamble,
                                                         "parent": None})
            else:
                # headingless documents treat each preamble paragraph as its own topic
                for kind, content in preamble:
                    if kind == "table":
                        self._add_general_section(
                            source, None, {"title": doc_title, "items": [(kind, content)],
                                           "parent": None})
                    else:
                        self._add_loose_paragraph(source, content)

        # map numbered sections to their bodies for resolving "bagian n" faq pointers
        bodies: dict[int, str] = {}
        for section in sections:
            if section["number"] is not None:
                body = self._format_items(section["items"])
                if body:
                    bodies[section["number"]] = body

        for section in sections:
            if section["title"].strip().lower() in SKIPPED_HEADINGS:
                continue
            title_norm = section["title"].lower()
            if any(hint in title_norm for hint in FAQ_TITLE_HINTS):
                self._parse_faq(source, None, None, section["items"],
                                heading=section["title"], bodies=bodies)
                continue
            self._add_general_section(source, None, section)

        # combine h1 with its child sections (e.g. "visi, misi, dan tujuan") when compact
        for section in sections:
            if section["level"] != 1:
                continue
            if any(hint in section["title"].lower() for hint in FAQ_TITLE_HINTS):
                continue
            children = [s for s in sections if s["parent"] is section
                        and s["title"].strip().lower() not in SKIPPED_HEADINGS]
            if not children:
                continue
            parts = []
            own = self._format_items(section["items"])
            if own:
                parts.append(own)
            for child in children:
                body = self._format_items(child["items"])
                if body:
                    parts.append(f"{child['title']}:\n{body}")
            if not parts:
                continue
            text = f"**{section['title']}**\n" + "\n\n".join(parts)
            if len(text) <= 1800:
                self._add(Entry("section", text, [section["title"]], source, None,
                                heading=section["title"]))

    def _add_loose_paragraph(self, source: str, text: str):
        """store a paragraph from a headingless document using its first line as the title"""
        lines = text.splitlines()
        title = lines[0].rstrip(" :")
        body = "\n".join(re.sub(r"^-\s*", "• ", ln) for ln in lines[1:])
        answer = f"**{title}**\n{body}" if body else text
        keys = [title, text]
        keys += [ln.lstrip("-• ").strip() for ln in lines[1:] if len(ln.strip()) > 3]
        if re.search(r"\b(jl\.|jalan)\b", text, re.IGNORECASE) or "40559" in text:
            keys += ["alamat kampus UNAI", "lokasi kampus UNAI",
                     "alamat Universitas Advent Indonesia"]
        if re.search(r"\(?\+?62\)?[\s-]?\d", text):
            keys += ["telepon UNAI", "nomor telepon UNAI", "kontak UNAI"]
        if "@" in text:
            keys += ["email UNAI", "kontak email UNAI"]
        fac = faculty_from_title(title)
        if fac:
            label = FACULTY_NAMES[fac]
            keys = [k if label.lower() in k.lower() else f"{k} {label}" for k in keys]
        self._add(Entry("section", answer, keys, source, fac, heading=title))
        self.vocabulary.update(normalize(title).split())

    def _add_general_section(self, source, fac, section):
        body = self._format_items(section["items"])
        if not body:
            return
        title = section["title"]
        parent = section["parent"]["title"] if section["parent"] else ""
        self._add(Entry(
            "section", f"**{title}**\n{body}",
            [title, f"{parent} {title}".strip(), f"{title}\n{body}"],
            source, fac, heading=title,
        ))
        self.vocabulary.update(normalize(title).split())
        for kind, content in section["items"]:
            if kind != "table":
                continue
            for key, value in content:
                if self._skip_row(key, value) or not key or key.lower() in REDUNDANT_ROW_KEYS:
                    continue
                row_fac = faculty_from_title(key)
                if key.lower() == "website" and row_fac:
                    self.faculty_websites[row_fac] = value.split()[0]
                label = " ".join(
                    part for part in (title, FACULTY_NAMES.get(row_fac, "")) if part
                ).strip()
                if "\n" in value:
                    val_txt = "\n" + "\n".join(f"   - {v}" for v in value.splitlines())
                else:
                    val_txt = f" {value}"
                self._add(Entry(
                    "row", f"**{label}**\n{key}:{val_txt}",
                    [f"{key} {label}".strip(), f"{label} {key}: {value}".strip()],
                    source, row_fac, heading=title,
                ))
