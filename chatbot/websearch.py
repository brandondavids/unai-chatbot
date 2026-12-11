"""Live news and official website search for UNAI via RSS and WordPress REST APIs."""

from __future__ import annotations

import gzip
import html
import json
import re
import threading
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime

try:  # package mode
    from .config import (
        NEWS_CACHE_TTL,
        NEWS_FAILURE_TTL,
        NEWS_FEEDS,
        NEWS_HOME,
        NEWS_MAX_ITEMS,
        NEWS_SEARCH_API,
        NEWS_SEARCH_DOMAINS,
        NEWS_SUMMARY_CHARS,
        NEWS_TIMEOUT,
        NEWS_USER_AGENT,
        OFFICIAL_BASE,
        UNAI_WEBSITE,
        OFFICIAL_SEARCH_API,
        WEB_FALLBACK_CACHE_TTL,
        WEB_FALLBACK_FAILURE_TTL,
        WEB_FALLBACK_MAX_ITEMS,
        WEB_FALLBACK_TIMEOUT,
    )
    from .textutils import expand_slang, normalize
except ImportError:  # script mode
    from config import (
        NEWS_CACHE_TTL,
        NEWS_FAILURE_TTL,
        NEWS_FEEDS,
        NEWS_HOME,
        NEWS_MAX_ITEMS,
        NEWS_SEARCH_API,
        NEWS_SEARCH_DOMAINS,
        NEWS_SUMMARY_CHARS,
        NEWS_TIMEOUT,
        NEWS_USER_AGENT,
        OFFICIAL_BASE,
        UNAI_WEBSITE,
        OFFICIAL_SEARCH_API,
        WEB_FALLBACK_CACHE_TTL,
        WEB_FALLBACK_FAILURE_TTL,
        WEB_FALLBACK_MAX_ITEMS,
        WEB_FALLBACK_TIMEOUT,
    )
    from textutils import expand_slang, normalize


ID_MONTHS = (
    "Januari", "Februari", "Maret", "April", "Mei", "Juni",
    "Juli", "Agustus", "September", "Oktober", "November", "Desember",
)
TAG_RE = re.compile(r"<[^>]+>")
SPACE_RE = re.compile(r"\s+")
WP_FOOTER_RE = re.compile(
    r"\s*The post .*? appeared first on .*?(?:\.\s*)?$", re.IGNORECASE | re.DOTALL
)
MEGAZINE_TITLE_RE = re.compile(r"^edisi\s+\d+$", re.IGNORECASE)

CAMPUS_RE = re.compile(
    r"\b(unai|universitas advent indonesia|advent|kampus|campus)\b", re.IGNORECASE
)
STRONG_NEWS_RE = re.compile(r"\b(berita|kabar|pengumuman|news)\b", re.IGNORECASE)
GENERIC_NEWS_RE = re.compile(
    r"\b(apa yang baru|apa yang terbaru|apa yang terakhir|ada apa|kegiatan terbaru|"
    r"agenda terbaru|prestasi terbaru|info terbaru|informasi terbaru|informasi terkini|"
    r"update terbaru|update terkini|what s new|whats new|what is new|latest news|"
    r"recent news|any news|news about|update on)\b",
    re.IGNORECASE,
)
OFFTOPIC_NEWS_RE = re.compile(
    r"\b(politik|pemilu|presiden|menteri|pemerintah|dpr|sepak bola|sepakbola|liga|"
    r"artis|selebriti|hiburan|film|musik|cuaca|gempa|banjir|saham|bitcoin|kripto|"
    r"crypto|luar negeri|pilpres|pilkada|football|soccer|politics|election|"
    r"president|weather|movie|music|stock)\b",
    re.IGNORECASE,
)
SPECIFIC_TOPIC_RE = re.compile(
    r"\b(akreditasi|dekan|rektor|biaya|ukt|spp|beasiswa|sks|semester|kurikulum|"
    r"mata kuliah|prodi|program studi|jurusan|pendaftaran|daftar|syarat|alamat|"
    r"telepon|kontak|email|visi|misi|sejarah|fasilitas|asrama|dosen|wisuda|"
    r"laboratorium|perpustakaan)\b",
    re.IGNORECASE,
)

NEWS_STOPWORDS = {
    "berita", "kabar", "pengumuman", "news", "informasi", "info", "update",
    "terbaru", "terkini", "terakhir", "baru", "latest", "recent", "new",
    "unai", "universitas", "advent", "indonesia", "kampus", "campus",
    "apa", "yang", "di", "dari", "dan", "atau", "untuk", "tentang", "mengenai",
    "the", "what", "whats", "is", "in", "of", "about", "on", "any",
    "sebutkan", "jelaskan", "berikan", "tolong", "dong", "sih", "ya",
    "kapan", "dimana", "mana", "berapa", "siapa", "bagaimana", "mengapa",
    "kenapa", "apakah", "gimana", "adalah", "itu", "ini", "ada", "bisa",
    "dapat", "harus", "cara", "seputar", "resmi", "official",
}
BLOCKED_TITLES = {"hak cipta", "privasi", "merek dagang"}
PROGRAM_TERMS = {
    "akuntansi", "manajemen", "farmasi", "biologi", "keperawatan", "ners",
    "informatika", "filsafat", "teologi", "matematika", "bisnis",
}
CONTACT_QUERY_RE = re.compile(
    r"\b(telepon|telp|nomor|kontak|hubungi|email|alamat|contact|phone|address)\b",
    re.IGNORECASE,
)
CONTACT_PAGE_RE = re.compile(
    r"\b(kontak|contact|hubungi|informasi publik|tentang|about|profil|alamat|location)\b",
    re.IGNORECASE,
)


@dataclass
class NewsItem:
    """single news or official site search result"""

    title: str
    link: str
    published: str = ""
    summary: str = ""
    stamp: float = 0.0


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _plain(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", text, flags=re.IGNORECASE | re.DOTALL)
    text = TAG_RE.sub(" ", text)
    text = WP_FOOTER_RE.sub(" ", text)
    return SPACE_RE.sub(" ", text).strip()


def _relevant_excerpt(text: str, words: list[str]) -> str:
    """extract a snippet centered around the first matching query keyword"""
    lower = text.lower()
    positions = [lower.find(word) for word in words if lower.find(word) >= 0]
    if positions:
        start = max(0, min(positions) - 80)
        snippet = text[start:start + NEWS_SUMMARY_CHARS * 2]
        if start > 0:
            parts = snippet.split(" ", 1)
            if len(parts) > 1:
                snippet = parts[1]
    else:
        snippet = text[:NEWS_SUMMARY_CHARS * 2]
    return _shorten(snippet.strip(" ,.;:-"))


def _format_date(raw: str) -> str:
    try:
        moment = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return ""
    if moment is None:
        return ""
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone(timedelta(hours=7)))
    return f"{moment.day} {ID_MONTHS[moment.month - 1]} {moment.year}"


def _timestamp(raw: str) -> float:
    try:
        moment = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return 0.0
    if moment is None:
        return 0.0
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def _parse_iso(raw: str) -> datetime | None:
    try:
        moment = datetime.fromisoformat((raw or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.astimezone(timezone(timedelta(hours=7)))


def _format_iso_date(raw: str) -> str:
    moment = _parse_iso(raw)
    if moment is None:
        return ""
    return f"{moment.day} {ID_MONTHS[moment.month - 1]} {moment.year}"


def _shorten(text: str, limit: int = NEWS_SUMMARY_CHARS) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0].rstrip(" ,.;:")
    return f"{cut}..."


def _fetch_url(url: str, timeout: int = NEWS_TIMEOUT) -> str:
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": NEWS_USER_AGENT,
            "Accept": "application/rss+xml, application/json, application/xml, "
                      "text/html;q=0.9, */*;q=0.8",
            "Accept-Encoding": "identity",
            "Accept-Language": "id,en;q=0.7",
        },
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read(2_000_000)
        if (response.headers.get("Content-Encoding") or "").lower() == "gzip":
            data = gzip.decompress(data)
        charset = response.headers.get_content_charset() or "utf-8"
    return data.decode(charset, errors="replace")


def parse_feed(xml_text: str) -> list[NewsItem]:
    """parse rss/atom xml into filtered newsitem records"""
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    items: list[NewsItem] = []
    for node in root.iter():
        if _local_name(node.tag) != "item":
            continue
        title = link = pub_date = description = content = ""
        categories: list[str] = []
        for child in node:
            name = _local_name(child.tag)
            value = child.text or ""
            if name == "title":
                title = _plain(value)
            elif name == "link":
                link = value.strip()
            elif name in {"pubdate", "published", "updated"}:
                pub_date = value
            elif name == "description":
                description = value
            elif name in {"encoded", "content"}:
                content = value
            elif name == "category":
                categories.append(_plain(value))
        if not title or not link:
            continue
        if MEGAZINE_TITLE_RE.match(title):
            continue
        if any("news & views" in category.lower() for category in categories):
            continue
        summary = _plain(description) or _plain(content)
        if not summary:
            summary = title
        items.append(NewsItem(
            title=title,
            link=link,
            published=_format_date(pub_date),
            summary=_shorten(summary),
            stamp=_timestamp(pub_date),
        ))
    return items


class NewsSearch:
    """in-memory cached unai news fetcher and official website fallback search"""

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self._items: list[NewsItem] = []
        self._fetched_at = 0.0
        self._failed_until = 0.0
        self._web_cache: dict[str, tuple[float, list[NewsItem]]] = {}
        self._official_cache: dict[str, tuple[float, list[NewsItem]]] = {}
        self._official_failed_until = 0.0
        self._lock = threading.Lock()

    def _log(self, *args):
        if self.verbose:
            print(*args, flush=True)

    @staticmethod
    def is_news_query(text: str) -> bool:
        """return true when the user is asking for campus news or latest updates"""
        norm = normalize(expand_slang(text or ""))
        if not norm:
            return False
        if OFFTOPIC_NEWS_RE.search(norm) and not CAMPUS_RE.search(norm):
            return False
        strong_news = bool(STRONG_NEWS_RE.search(norm))
        generic_news = bool(GENERIC_NEWS_RE.search(norm))
        if SPECIFIC_TOPIC_RE.search(norm) and not strong_news:
            return False
        return strong_news or generic_news

    def fetch(self, limit: int = NEWS_MAX_ITEMS, force: bool = False) -> list[NewsItem]:
        now = time.time()
        with self._lock:
            if not force and self._items and now - self._fetched_at < NEWS_CACHE_TTL:
                return self._items[:limit]
            if not force and now < self._failed_until:
                return []

        collected: list[NewsItem] = []
        for feed in NEWS_FEEDS:
            try:
                collected.extend(parse_feed(_fetch_url(feed)))
            except Exception as exc:  # slow network, dns error, or changed feed format
                self._log(f"[warn] Gagal membaca berita {feed}: {exc}")

        unique: dict[str, NewsItem] = {}
        for item in collected:
            key = item.link.rstrip("/") or normalize(item.title)
            if key not in unique:
                unique[key] = item
        items = sorted(unique.values(), key=lambda item: item.stamp, reverse=True)

        with self._lock:
            if items:
                self._items = items
                self._fetched_at = time.time()
                self._failed_until = 0.0
            else:
                self._failed_until = time.time() + NEWS_FAILURE_TTL
        return items[:limit]

    @staticmethod
    def _keywords(text: str) -> list[str]:
        words = normalize(expand_slang(text or "")).split()
        return [
            word for word in dict.fromkeys(words)
            if len(word) >= 3 and word not in NEWS_STOPWORDS
        ]

    def search(self, query: str, limit: int = NEWS_MAX_ITEMS) -> list[NewsItem]:
        """search cached news by keywords, falling back to latest feed items or wp search"""
        items = self.fetch(limit=max(30, limit))
        words = self._keywords(query)
        if not words:
            return items[:limit]

        if items:
            scored: list[tuple[int, float, NewsItem]] = []
            for item in items:
                blob = normalize(f"{item.title} {item.summary}")
                hits = sum(1 for word in words if word in blob)
                if hits:
                    scored.append((hits, item.stamp, item))
            if scored:
                scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
                return [item for _, _, item in scored[:limit]]

        return self._search_site(words, limit)

    def _search_site(self, words: list[str], limit: int,
                     timeout: int = NEWS_TIMEOUT) -> list[NewsItem]:
        """query the official news.unai.edu wordpress posts api"""
        key = " ".join(words)
        now = time.time()
        with self._lock:
            cached = self._web_cache.get(key)
            if cached and now - cached[0] < NEWS_CACHE_TTL:
                return cached[1][:limit]

        params = urllib.parse.urlencode({
            "search": key,
            "per_page": limit,
            "_fields": "title,link,date,excerpt",
        })
        url = f"{NEWS_SEARCH_API}?{params}"
        try:
            payload = _fetch_url(url, timeout=timeout)
            posts = json.loads(payload)
        except Exception as exc:  # api down, invalid json, or timeout
            self._log(f"[warn] Pencarian berita UNAI gagal: {exc}")
            posts = []

        results: list[NewsItem] = []
        seen: set[str] = set()
        if isinstance(posts, list):
            for post in posts:
                if not isinstance(post, dict):
                    continue
                title = _plain(str(post.get("title", {}).get("rendered", "")))
                link = str(post.get("link", "")).strip()
                host = urllib.parse.urlparse(link).netloc.lower()
                if MEGAZINE_TITLE_RE.match(title) or normalize(title) in BLOCKED_TITLES:
                    continue
                if not title or not link or not any(
                        host == domain or host.endswith("." + domain)
                        for domain in NEWS_SEARCH_DOMAINS):
                    continue
                clean_link = link.rstrip("/")
                if clean_link in seen:
                    continue
                seen.add(clean_link)
                raw_date = str(post.get("date", ""))
                moment = _parse_iso(raw_date)
                results.append(NewsItem(
                    title=title,
                    link=link,
                    published=_format_iso_date(raw_date),
                    summary=_shorten(_plain(str(post.get("excerpt", {}).get("rendered", "")))),
                    stamp=moment.timestamp() if moment else 0.0,
                ))
                if len(results) >= limit:
                    break

        results.sort(key=lambda item: item.stamp, reverse=True)
        if results:
            with self._lock:
                self._web_cache[key] = (now, results)
        return results

    def _fetch_official_results(self, words: list[str]) -> list[dict]:
        """search www.unai.edu progressively from 4 keywords down to 1"""
        for count in (4, 2, 1):
            query = " ".join(words[:count]).strip()
            if not query:
                continue
            params = urllib.parse.urlencode({"search": query, "per_page": 6})
            try:
                payload = _fetch_url(
                    f"{OFFICIAL_SEARCH_API}?{params}",
                    timeout=WEB_FALLBACK_TIMEOUT,
                )
                results = json.loads(payload)
            except Exception as exc:
                self._log(f"[warn] Pencarian situs resmi UNAI gagal: {exc}")
                with self._lock:
                    self._official_failed_until = time.time() + WEB_FALLBACK_FAILURE_TTL
                return []
            if isinstance(results, list) and results:
                with self._lock:
                    self._official_failed_until = 0.0
                return results
        return []

    @staticmethod
    def _filter_results(items: list[NewsItem], words: list[str], query: str) -> list[NewsItem]:
        if not items:
            return []
        required = min(2, len(words))
        specific = [word for word in words if word in PROGRAM_TERMS]
        contact_query = bool(CONTACT_QUERY_RE.search(normalize(expand_slang(query or ""))))
        kept: list[NewsItem] = []
        for item in items:
            if normalize(item.title) in BLOCKED_TITLES:
                continue
            blob = normalize(f"{item.title} {item.summary}")
            if contact_query:
                if not CONTACT_PAGE_RE.search(normalize(f"{item.title} {item.link}")):
                    continue
            elif sum(1 for word in words if word in blob) < required:
                continue
            if specific and not any(word in blob for word in specific):
                continue
            kept.append(item)
        return kept

    def search_web(self, query: str, limit: int = WEB_FALLBACK_MAX_ITEMS) -> list[NewsItem]:
        """search official unai sites when local campus documents lack the answer"""
        words = self._keywords(query)
        if not words:
            return []
        if set(words) <= {"website", "situs"}:
            return [NewsItem(
                title="Website Resmi UNAI",
                link=UNAI_WEBSITE,
                summary="Situs web resmi Universitas Advent Indonesia.",
            )]
        key = " ".join(words[:6])
        now = time.time()
        with self._lock:
            cached = self._official_cache.get(key)
            if cached:
                ttl = WEB_FALLBACK_CACHE_TTL if cached[1] else WEB_FALLBACK_FAILURE_TTL
                if now - cached[0] < ttl:
                    return cached[1][:limit]
            main_site_blocked = now < self._official_failed_until

        raw_results = [] if main_site_blocked else self._fetch_official_results(words)
        items: list[NewsItem] = []
        if raw_results:
            priority = {"page": 0, "post": 1, "wprss_feed_item": 2, "avada_portfolio": 3}
            candidates: list[tuple[int, str, str, dict]] = []
            seen: set[str] = set()
            for row in raw_results:
                if not isinstance(row, dict):
                    continue
                title = _plain(str(row.get("title", "")))
                url = str(row.get("url", "")).strip()
                subtype = str(row.get("subtype", ""))
                if not title or not url:
                    continue
                host = urllib.parse.urlparse(url).netloc.lower()
                if not any(host == domain or host.endswith("." + domain)
                           for domain in NEWS_SEARCH_DOMAINS):
                    continue
                if url.lower().endswith((".pdf", ".jpg", ".jpeg", ".png", ".zip")):
                    continue
                norm_title = normalize(title)
                if norm_title in seen or norm_title in BLOCKED_TITLES:
                    continue
                seen.add(norm_title)
                candidates.append((priority.get(subtype, 9), title, url, row))
            candidates.sort(key=lambda item: item[0])

            for index, (_, title, url, row) in enumerate(candidates[:limit]):
                display_url = url.replace("https://unai.edu", OFFICIAL_BASE)
                display_url = display_url.replace("http://unai.edu", OFFICIAL_BASE)
                summary = ""
                published = ""
                stamp = 0.0
                if index < 2:
                    self_link = ""
                    links = row.get("_links")
                    if isinstance(links, dict):
                        self_links = links.get("self")
                        if (isinstance(self_links, list) and self_links
                                and isinstance(self_links[0], dict)):
                            self_link = str(self_links[0].get("href", ""))
                    if self_link:
                        rest_url = self_link.replace("https://unai.edu", OFFICIAL_BASE)
                        rest_url = rest_url.replace("http://unai.edu", OFFICIAL_BASE)
                        try:
                            detail = json.loads(_fetch_url(
                                f"{rest_url}?_fields=title,link,date,excerpt,content",
                                timeout=WEB_FALLBACK_TIMEOUT,
                            ))
                            content = detail.get("content", {}) if isinstance(detail, dict) else {}
                            if not isinstance(content, dict):
                                content = {}
                            rendered = str(content.get("rendered", ""))
                            if not rendered:
                                excerpt = detail.get("excerpt", {}) if isinstance(detail, dict) else {}
                                if isinstance(excerpt, dict):
                                    rendered = str(excerpt.get("rendered", ""))
                            raw_date = str(detail.get("date", "")) if isinstance(detail, dict) else ""
                            published = _format_iso_date(raw_date)
                            moment = _parse_iso(raw_date)
                            stamp = moment.timestamp() if moment else 0.0
                            if rendered:
                                summary = _relevant_excerpt(_plain(rendered), words)
                        except Exception as exc:
                            self._log(f"[warn] Gagal membaca halaman resmi {self_link}: {exc}")
                if not summary:
                    summary = title
                items.append(NewsItem(title=title, link=display_url, published=published,
                                      summary=summary, stamp=stamp))
            items = self._filter_results(items, words, query)

        if not items:
            items = self._filter_results(
                self._search_site(words, limit * 2, timeout=WEB_FALLBACK_TIMEOUT),
                words, query,
            )

        with self._lock:
            self._official_cache[key] = (now, items)
        return items[:limit]

    @staticmethod
    def sources(items: list[NewsItem] | None = None) -> list[str]:
        names: list[str] = []
        for item in items or []:
            host = urllib.parse.urlparse(item.link).netloc.lower()
            if host and host not in names:
                names.append(host)
        if not names:
            names.append("UNAI News (news.unai.edu)")
        return names

    @staticmethod
    def render_text(items: list[NewsItem], limit: int = 4) -> str:
        lines = ["**Berita terbaru UNAI**"]
        for item in items[:limit]:
            when = f" ({item.published})" if item.published else ""
            lines.append(f"• **{item.title}**{when}")
            if item.summary:
                lines.append(f"  {item.summary}")
            if item.link:
                lines.append(f"  {item.link}")
        lines.append(f"Selengkapnya: {NEWS_HOME}")
        return "\n".join(lines)

    @staticmethod
    def render_context(items: list[NewsItem], budget: int) -> str:
        parts: list[str] = []
        remaining = budget
        for item in items:
            block = (
                f"Judul: {item.title}\n"
                f"Tanggal: {item.published or 'tidak diketahui'}\n"
                f"Ringkasan: {item.summary or 'tidak tersedia'}\n"
                f"Tautan: {item.link}"
            )
            if len(block) > remaining:
                block = block[:max(0, remaining)]
            if not block:
                break
            parts.append(block)
            remaining -= len(block)
            if remaining <= 300:
                break
        return "\n\n".join(parts).strip()

    @staticmethod
    def render_web_text(items: list[NewsItem], limit: int = 3) -> str:
        lines = ["**Informasi dari situs resmi UNAI**"]
        for item in items[:limit]:
            lines.append(f"• **{item.title}**")
            if item.summary and normalize(item.summary) != normalize(item.title):
                lines.append(f"  {item.summary}")
            if item.link:
                lines.append(f"  {item.link}")
        return "\n".join(lines)

    @staticmethod
    def render_web_context(items: list[NewsItem], budget: int) -> str:
        parts: list[str] = []
        remaining = budget
        for item in items:
            block = f"{item.title}\n{item.summary}\n{item.link}"
            if len(block) > remaining:
                block = block[:max(0, remaining)]
            if not block:
                break
            parts.append(block)
            remaining -= len(block)
            if remaining <= 300:
                break
        return "\n\n".join(parts).strip()


__all__ = ["NewsItem", "NewsSearch", "parse_feed"]
