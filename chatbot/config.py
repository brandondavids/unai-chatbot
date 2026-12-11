"""Central configuration for UNAI Chatbot."""

from __future__ import annotations

import os
import re
from pathlib import Path

# paths
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_DIR = Path(os.environ.get("UNAI_DATA_DIR", PROJECT_DIR / "data"))
CACHE_DIR = BASE_DIR / ".cache"
MODEL_DIR = Path(os.environ.get("UNAI_MODEL_DIR", BASE_DIR / ".models"))
WEB_DIR = PROJECT_DIR / "web"

# models (multilingual bert retriever and local 4-bit gguf generator)
EMBED_MODEL_ID = os.environ.get(
    "UNAI_BOT_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
MAX_SEQ_LEN = 128

LLM_REPO_ID = os.environ.get("UNAI_LLM_REPO", "Qwen/Qwen2.5-1.5B-Instruct-GGUF")
LLM_FILENAME = os.environ.get("UNAI_LLM_FILE", "qwen2.5-1.5b-instruct-q4_k_m.gguf")
LLM_PATH = Path(os.environ.get("UNAI_LLM_PATH", MODEL_DIR / LLM_FILENAME))
LLM_DISABLED = os.environ.get("UNAI_LLM_DISABLE", "").strip().lower() in {"1", "true", "ya", "yes"}
LLM_N_CTX = int(os.environ.get("UNAI_LLM_CTX", "4096"))
LLM_N_BATCH = int(os.environ.get("UNAI_LLM_BATCH", "256"))
LLM_THREADS = int(os.environ.get("UNAI_LLM_THREADS", str(min(6, os.cpu_count() or 4))))
LLM_MAX_TOKENS = int(os.environ.get("UNAI_LLM_MAX_TOKENS", "520"))
# validator character cap (0 = unlimited; generation is already bounded by llm_max_tokens)
MAX_REPLY_CHARS = int(os.environ.get("UNAI_MAX_REPLY_CHARS", "0"))
LLM_SMALLTALK_TOKENS = int(os.environ.get("UNAI_LLM_SMALLTALK_TOKENS", "120"))
LLM_TEMPERATURE = float(os.environ.get("UNAI_LLM_TEMPERATURE", "0.3"))
LLM_TOP_P = float(os.environ.get("UNAI_LLM_TOP_P", "0.9"))
LLM_REPEAT_PENALTY = float(os.environ.get("UNAI_LLM_REPEAT_PENALTY", "1.1"))
LLM_CONTEXT_CHARS = int(os.environ.get("UNAI_LLM_CONTEXT_CHARS", "3000"))

# calibrated retrieval thresholds and scoring weights
ANSWER_THRESHOLD = 0.50
WEAK_THRESHOLD = 0.64
AMBIGUITY_MARGIN = 0.03
FACULTY_BOOST = 0.09
GENERAL_PENALTY = 0.09
UNIVERSITY_BOOST = 0.07
UNIVERSITY_ATTR_BOOST = 0.15
LEXICAL_WEIGHT = 0.50
FACULTY_MISMATCH = 0.035
UNIVERSITY_FACULTY_PENALTY = 0.05
PROGRAM_BOOST = 0.15
ATTR_ROW_BOOST = 0.16
ATTR_OTHER_BOOST = 0.11
ATTR_MISS_PENALTY = 0.38
HISTORY_PENALTY = 0.13
LIST_BOOST = 0.22
CONTACT_FAQ_BOOST = 0.62
# separate leader roles because digits like "1" in "wakil rektor 1" are dropped as short tokens
LEADER_ROLE_BOOST = 0.40
LEADER_ROLE_PENALTY = 0.25
# demote answers that only point to another section ("daftar ada di bagian 2")
POINTER_ANSWER_PENALTY = 0.30

# identity and official urls
BOT_NAME = "Chatbot UNAI"
UNAI_WEBSITE = "https://unai.edu"
PMB_WEBSITE = "https://pmb.unai.edu/"

# live news (rss first, then wordpress rest api) and official site fallback
NEWS_FEEDS = (
    "https://news.unai.edu/category/berita/feed/",
    "https://news.unai.edu/feed/",
)
NEWS_HOME = "https://news.unai.edu/"
NEWS_SEARCH_API = "https://news.unai.edu/wp-json/wp/v2/posts"
NEWS_SEARCH_DOMAINS = ("unai.edu", "news.unai.edu")
OFFICIAL_SEARCH_API = "https://www.unai.edu/wp-json/wp/v2/search"
OFFICIAL_BASE = "https://www.unai.edu"
WEB_FALLBACK_MAX_ITEMS = 3
WEB_FALLBACK_TIMEOUT = 8
WEB_FALLBACK_CACHE_TTL = 600
WEB_FALLBACK_FAILURE_TTL = 60
NEWS_CACHE_TTL = 600          # seconds; in-memory news cache ttl
NEWS_FAILURE_TTL = 60         # seconds; retry backoff after fetch failure
NEWS_TIMEOUT = 12             # seconds per http request
NEWS_MAX_ITEMS = 6
NEWS_SUMMARY_CHARS = 240
NEWS_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36 ChatbotUNAI/1.0"
)

# faculties and campus keywords
FACULTY_NAMES = {
    "FEKON": "Fakultas Ekonomi",
    "FFIL": "Fakultas Filsafat",
    "FTI": "Fakultas Teknologi Informasi",
    "FKIP": "Fakultas Keguruan dan Ilmu Pendidikan",
    "FMIPA": "Fakultas Matematika dan Ilmu Pengetahuan Alam",
    "FIK": "Fakultas Ilmu Keperawatan",
}

FACULTY_ALIASES_STRONG = {
    # keep legacy "fe" as an alias; official code is "fekon"
    "FEKON": ["fakultas ekonomi", "fekon", "fe", "bisnis digital", "magister manajemen"],
    "FFIL": ["fakultas filsafat", "ffil", "ilmu filsafat", "magister ilmu filsafat", "teologi"],
    # exclude "ilmu komputer" since unai has no faculty of computer science
    "FTI": ["fakultas teknologi informasi", "fti", "teknik informatika", "sistem informasi",
            "teknologi informasi"],
    "FKIP": ["fakultas keguruan dan ilmu pendidikan", "fakultas keguruan", "fkip", "keguruan",
             "pendidikan matematika", "pendidikan bahasa inggris"],
    "FMIPA": ["fakultas matematika dan ilmu pengetahuan alam", "fakultas matematika",
              "fakultas mipa", "fmipa", "mipa"],
    "FIK": ["fakultas ilmu keperawatan", "fakultas keperawatan", "ilmu keperawatan", "fik",
            "fkep"],
}
FACULTY_ALIASES_WEAK = {
    "FEKON": ["ekonomi", "akuntansi", "manajemen"],
    "FFIL": ["filsafat", "pendeta"],
    "FTI": ["informatika", "komputer"],
    "FKIP": ["ilmu pendidikan"],
    "FMIPA": ["matematika", "ilmu pengetahuan alam", "biologi", "farmasi"],
    "FIK": ["keperawatan", "perawat", "nursing"],
}
FACULTY_ALIASES_UPPER = {"FTI": ["TI", "SI", "IT"], "FIK": ["NERS"]}

# official acronym expansions allowed even when absent from retrieved context
ACRONYM_EXPANSIONS = {
    "OSPEK": "Orientasi Studi dan Pengenalan Kampus",
}

# english faculty names for validating english llm replies
FACULTY_NAMES_EN = {
    "FEKON": "Faculty of Economics",
    "FFIL": "Faculty of Philosophy",
    "FTI": "Faculty of Information Technology",
    "FKIP": "Faculty of Teacher Training and Education",
    "FMIPA": "Faculty of Mathematics and Natural Sciences",
    "FIK": "Faculty of Nursing",
}

# inverted english phrasing occasionally produced by the small llm (e.g. "technology information faculty")
FACULTY_EN_EXTRA = ("technology information",)

STRONG_KEYWORDS = {
    "unai", "advent", "adventist", "kampus", "campus", "universitas", "university", "univ",
    "fakultas", "faculty", "prodi", "program studi", "jurusan", "major", "dekan", "dean",
    "rektor", "rector", "rektorat", "wakil rektor", "yayasan", "kuliah", "perkuliahan",
    "mahasiswa", "mahasiswi", "maba", "student", "students", "dosen", "lecturer", "alumni",
    "pendaftaran", "daftar", "mendaftar", "registrasi", "register", "admission", "enroll",
    "pmb", "ospek", "akreditasi", "terakreditasi", "accreditation", "accredited", "beasiswa",
    "scholarship", "asrama", "berasrama", "dormitory", "dorm", "sks", "semester",
    "kurikulum", "curriculum", "mata kuliah", "skripsi", "wisuda", "yudisium", "magang",
    "internship", "imersif", "sertifikasi", "certification", "lppm", "jurnal", "sarjana",
    "magister", "pascasarjana", "peminatan", "konsentrasi", "kalender akademik", "biro",
    "upt", "perpustakaan", "student labor", "lulusan", "kemahasiswaan", "tuition", "spp",
    "ukt", "parongpong", "tridharma", "tri dharma", "business office", "gmahk",
    # tuition and payment terms
    "biaya kuliah", "biaya pendidikan", "biaya masuk", "biaya semester", "uang kuliah",
    "uang semester", "uang pendidikan", "daftar ulang", "pembayaran kuliah", "tarif kuliah",
    # academic and lab terms
    "matkul", "krs", "kartu rencana studi", "jadwal kuliah", "praktikum", "laboratorium",
    "lab", "dosen pembimbing", "pembimbing akademik", "dospem", "kelas karyawan",
    "kelas ekstensi",
    # student life terms
    "maba", "kating", "kakak tingkat", "asisten dosen", "asdos", "ipk", "transkrip",
    "cuti kuliah", "drop out", "semester pendek", "program magister", "program doktor",
}
WEAK_KEYWORDS = {
    "alamat", "lokasi", "letak", "telepon", "telp", "nomor", "kontak", "hubungi", "email",
    "website", "situs", "biaya", "jadwal", "visi", "misi", "tujuan", "sejarah", "berdiri",
    "keunggulan", "kelebihan", "fasilitas", "syarat", "persyaratan", "dokumen", "berkas",
    "address", "location", "contact", "phone", "fee", "fees", "history", "vision", "mission",
    "pimpinan", "ketua", "sekretaris", "bendahara", "prospek", "bidang keahlian", "pengurus",
    # news and event terms (still gated by semantic ood check)
    "berita", "kabar", "pengumuman", "agenda", "acara", "kegiatan", "prestasi", "seminar",
    "workshop", "webinar", "lomba", "kompetisi", "juara", "hibah", "penelitian",
    "pengabdian", "kerja sama", "kerjasama", "kunjungan", "dies natalis", "wisudawan",
    "informasi", "info", "terbaru", "terkini", "update",
    # general facility and location terms
    "kafetaria", "kantin", "kapel", "klinik", "gedung", "ruang kelas",
    # dorm worship and dining terms (data/data_worship_dining.docx)
    "worship", "ibadah", "kebaktian", "makan", "makanan", "dining", "menu",
    "sarapan", "meal", "breakfast", "lunch", "dinner", "brunch", "food",
    "bandung", "cimahi", "lembang", "cihideung", "kolonel masturi", "jawa barat",
}

UNIVERSITY_LEVEL_WORDS = {"unai", "universitas", "university", "kampus", "campus", "rektor",
                          "rector", "yayasan", "wakil rektor", "advent"}

OTHER_UNIVERSITIES = [
    "universitas indonesia", "itb", "ugm", "unpad", "ipb", "undip", "unair", "binus",
    "telkom university", "universitas telkom", "unpar", "maranatha", "trisakti",
    "atma jaya", "gunadarma", "harvard", "stanford", "oxford", "cambridge", "unpas",
    "uin", "unej", "uns", "unhas", "usu", "unsri", "unud", "untar", "petra", "president university",
]
OTHER_UNIVERSITIES_UPPER = ["UI", "ITS", "UB", "MIT", "NUS", "UPI", "UPH", "UNY", "UMN"]

# study programs absent from unai so queries like "teknik sipil" do not match "teknik informatika"
NON_UNAI_PROGRAMS = [
    "teknik sipil", "teknik mesin", "teknik elektro", "teknik industri",
    "kedokteran", "kedokteran gigi", "hukum", "psikologi", "arsitektur",
    "desain grafis", "desain komunikasi visual", "ilmu komunikasi",
    "hubungan internasional", "sastra", "kebidanan", "veteriner",
    "kehutanan", "pertanian", "kelautan", "perhotelan", "pariwisata",
    "tata boga",
    # omit "rekayasa perangkat lunak" here because it is a valid teknik informatika course
    "ilmu komputer", "teknologi pangan", "administrasi bisnis",
    "sekretari", "perbankan", "asuransi",
]

# rejected only when asked as a study program ("jurusan x" / "prodi x"), not as a course
NON_UNAI_PROGRAM_PHRASES = [
    "rekayasa perangkat lunak", "perangkat lunak", "sains data", "data science",
    "kecerdasan buatan", "cyber security", "keamanan siber",
]

# off-campus topics rejected when neither unai nor a faculty is mentioned
NON_CAMPUS_TOPICS = NON_UNAI_PROGRAMS + [
    "cpns", "pns", "polisi", "tni", "presiden", "politik",
    "pemilu", "pilkada", "sepak bola", "sepakbola", "liga", "artis",
    "selebriti", "hiburan", "film", "musik", "cuaca", "hotel bintang",
    "restoran", "perusahaan", "saham", "bitcoin", "kripto", "crypto",
    "beasiswa luar negeri", "biaya hidup", "football", "soccer",
    "politics", "election", "president", "weather", "movie", "music",
    "stock", "cooking", "recipe",
]

OUT_OF_DOMAIN_EXAMPLES = [
    "siapa presiden indonesia sekarang", "bagaimana cuaca hari ini", "resep nasi goreng",
    "cara memasak rendang", "berapa hasil 25 dikali 4", "tolong buatkan kode program python",
    "rekomendasi film terbaru", "siapa pemenang piala dunia", "berita politik terbaru",
    "harga bitcoin hari ini", "apa itu fotosintesis", "jelaskan teori relativitas",
    "apa itu kecerdasan buatan", "jelaskan apa itu machine learning",
    "bagaimana cara kerja internet", "cara memperbaiki laptop yang rusak",
    "tips menurunkan berat badan", "lagu apa yang sedang populer",
    "terjemahkan kalimat ini ke bahasa inggris", "buatkan puisi tentang cinta",
    "ceritakan lelucon lucu", "sejarah kemerdekaan indonesia",
    "bagaimana kondisi ekonomi indonesia saat ini", "berapa biaya kuliah di universitas indonesia",
    "siapa rektor itb", "jurusan apa saja yang ada di ugm", "apa arti hidup",
    "ibu kota jepang apa", "cara install windows", "cara membuat akun instagram",
    "game apa yang seru dimainkan", "jadwal pertandingan sepak bola malam ini",
    "alamat rumah presiden", "nomor telepon polisi", "cara membuat website sendiri",
    "apa itu manajemen waktu", "tips belajar efektif untuk ujian", "cara investasi saham",
    "kerjakan pr matematika saya", "apa rumus luas lingkaran", "siapa penemu komputer",
    "bagaimana cara menjadi perawat yang baik", "obat untuk sakit kepala",
    "rekomendasi tempat wisata di bandung", "restoran enak di dekat sini",
    "who is the president of the united states", "what is the weather today",
    "write me a python script", "how to cook pasta", "tell me a joke",
    "what is the capital of france", "explain quantum physics",
]

# closed allowlist of unai study programs used by the reply validator
UNAI_PROGRAMS = [
    "akuntansi",
    "manajemen",
    "bisnis digital",
    "magister manajemen",
    "ilmu filsafat",
    "filsafat",
    "magister ilmu filsafat",
    "keperawatan",
    "ilmu keperawatan",
    "profesi ners",
    "ners",
    "magister keperawatan",
    "pendidikan matematika",
    "pendidikan bahasa inggris",
    "biologi",
    "farmasi",
    "teknik informatika",
    "sistem informasi",
]

# accepted short names for unai study programs in validator checks
PROGRAM_ALIASES = [
    "informatika",
    "sistem informasi",
    "ilmu keperawatan",
]

# canonical university leadership; hardcoded because source .docx spellings vary
UNIVERSITY_LEADERS = (
    {
        "role": "Rektor",
        "short": "",
        "name": "Dr. Milton Pardosi, M.A.R.",
        "aliases": (
            "rektor", "rektor unai", "pimpinan unai", "siapa rektor",
            "rektor universitas advent indonesia", "pimpinan universitas",
        ),
    },
    {
        "role": "Wakil Rektor 1 Bidang Akademik",
        "short": "PR1",
        "name": "Prof. Caroline V. Katemba, MA., TESL Ph.D",
        "aliases": (
            "wakil rektor 1", "wakil rektor 1 bidang akademik", "wr 1", "wr1",
            "perwakilan rektor 1", "perwakilan rektor 1 bidang akademik",
            "pr1", "pr 1", "pr 1 bidang akademik", "wakil rektor bidang akademik",
            "wakil rektor akademik",
        ),
    },
    {
        "role": "Wakil Rektor 2 Bidang Keuangan",
        "short": "PR2",
        "name": "Harlyn L. Siagian, SE., M.B.A., Ph.D",
        "aliases": (
            "wakil rektor 2", "wakil rektor 2 bidang keuangan", "wr 2", "wr2",
            "perwakilan rektor 2", "perwakilan rektor 2 bidang keuangan",
            "pr2", "pr 2", "pr 2 bidang keuangan", "wakil rektor bidang keuangan",
            "wakil rektor keuangan",
        ),
    },
    {
        "role": "Wakil Rektor 3 Bidang Kemahasiswaan",
        "short": "PR3",
        "name": "Dr. Gerry C. J. Takaria, D.Min.",
        "aliases": (
            "wakil rektor 3", "wakil rektor 3 bidang kemahasiswaan", "wr 3", "wr3",
            "perwakilan rektor 3", "perwakilan rektor 3 bidang kemahasiswaan",
            "pr3", "pr 3", "pr 3 bidang kemahasiswaan",
            "wakil rektor bidang kemahasiswaan", "wakil rektor kemahasiswaan",
        ),
    },
)

# standardize variant leader spellings and degrees across loaded entries
# match longest degrees first and consume trailing dots to avoid "m.a.r.r." or double periods
_LEADER_DEGREE = (
    r"(?:,?\s*(?:M\.A\.R|M\.B\.A|D\.Min|M\.Min|Ph\.?D|TESL|S\.E|MAR|MBA|M\.A|MA|SE)\.?)*"
)
LEADER_NAME_FIXES = (
    (rf"\b(?:Dr\.\s*)?Milton(?:\s+T\.)?\s+Pardosi{_LEADER_DEGREE}",
     "Dr. Milton Pardosi, M.A.R."),
    (rf"\b(?:Prof\.\s*)?Caroline(?:\s+V\.?)?\s*Katemba{_LEADER_DEGREE}",
     "Prof. Caroline V. Katemba, MA., TESL Ph.D"),
    (rf"\b(?:Dr\.\s*)?Harlyn(?:\s+L\.?)?\s+Siagian{_LEADER_DEGREE}",
     "Harlyn L. Siagian, SE., M.B.A., Ph.D"),
    (rf"\b(?:Dr\.\s*)?Gerry(?:\s+C\.\s*J\.?)?\s*Takaria{_LEADER_DEGREE}",
     "Dr. Gerry C. J. Takaria, D.Min."),
)

# known hallucinated faculty/program names checked before general entity validation
FORBIDDEN_ENTITIES = [
    "fakultas ilmu komputer",
    "fakultas ekonomi dan bisnis",
    "fakultas bisnis",
    "fakultas pariwisata",
    "fakultas teknik",
    "fakultas hukum",
    "fakultas kedokteran",
    "fakultas psikologi",
    "fakultas desain",
    "fakultas komunikasi",
    "program studi pariwisata",
    "prodi pariwisata",
    "jurusan pariwisata",
    "program studi rekayasa perangkat lunak",
    "prodi rekayasa perangkat lunak",
    "jurusan rekayasa perangkat lunak",
    "program studi perhotelan",
    "program studi teknik sipil",
]

# capitalized words that terminate entity-name regex captures (e.g. "fakultas teknologi informasi, anda...")
_ENTITY_STOP_WORDS = (
    "Anda", "Kamu", "Saya", "Kami", "Kita", "Mereka", "Ia", "Dia",
    "Bila", "Jika", "Kalau", "Untuk", "Dengan", "Pada", "Dari", "Ke",
    "Yang", "Ini", "Itu", "Adalah", "Yaitu", "Silakan", "Berikut",
    "Pertama", "Kedua", "Ketiga", "Keempat", "Kelima", "Selanjutnya",
    "Namun", "Tetapi", "Tapi", "Sedangkan", "Selain", "Setelah", "Sebelum",
    "Jadi", "Maka", "Oleh", "Dalam", "Secara", "Sebagai", "Agar", "Supaya",
    "Pendaftaran", "Pendaftar", "Calon", "Mahasiswa", "Biaya", "Total",
    # english equivalents
    "You", "Your", "Yours", "We", "Our", "Us", "They", "Their", "Them",
    "It", "Its", "This", "That", "These", "Those", "There", "Here",
    "The", "A", "An", "And", "Or", "But", "If", "When", "Where", "How",
    "What", "Which", "Who", "Why", "To", "For", "With", "From", "By",
    "At", "On", "In", "Of", "As", "Is", "Are", "Was", "Were", "Be",
    "First", "Second", "Third", "Fourth", "Fifth", "Next", "Then",
    "Finally", "Lastly", "Also", "After", "Before", "Please", "Kindly",
    "Visit", "Fill", "Pay", "Submit", "Complete", "Register", "Contact",
    "Follow", "Create", "Choose", "Select", "Upload", "Download",
)
# group alternation with \b so short words like "in" do not block "informasi"
_STOP_ALT = "(?:" + "|".join(sorted(_ENTITY_STOP_WORDS, key=len, reverse=True)) + r")\b"
# list connectors for indonesian and english entity names (keeps "mathematics and natural sciences" intact)
_NAME_SEP = (r"\s*(?:,|&|\bdan\b|\batau\b|\band\b|\bor\b)"
             r"\s*,?\s*(?:\bdan\b|\batau\b|\band\b|\bor\b)?\s*")

_PROPER_WORD = rf"(?!{_STOP_ALT}\b)[A-Z][\w&.'-]*"
_ENTITY_NAME = rf"({_PROPER_WORD}(?:{_NAME_SEP}{_PROPER_WORD}|\s+{_PROPER_WORD})*)"

_FACULTY_TRIGGER = r"(?i:fakultas|faculty|school|department)\s+(?:of\s+the\s+|of\s+)?"

FACULTY_MENTION_RE = re.compile(rf"\b{_FACULTY_TRIGGER}{_ENTITY_NAME}")

# inverted order ("technology information faculty"); requires 2+ proper words to skip "the faculty"
FACULTY_MENTION_TRAILING_RE = re.compile(
    rf"\b({_PROPER_WORD}\s+{_PROPER_WORD}(?:\s+{_PROPER_WORD})*)"
    rf"\s+(?i:faculty|fakultas|school|department)\b"
)

PROGRAM_MENTION_RE = re.compile(
    rf"\b(?i:program\s+studi|prodi|jurusan|program|study\s+program|major)\s+{_ENTITY_NAME}"
)
DEGREE_MENTION_RE = re.compile(
    rf"\b(?:S1|S2|S3|D3|D4|D-III|D-IV|(?i:profesi))\s+{_ENTITY_NAME}"
)

# connector and noise words trimmed from the edges of captured entity names
ENTITY_NOISE_WORDS = {
    "dan", "atau", "yang", "di", "ke", "dari", "pada", "untuk", "dengan", "serta",
    "ini", "itu", "tersebut", "lain", "lainnya", "berikut", "adalah", "yaitu",
    "memiliki", "mempunyai", "menyediakan", "terdiri", "tersedia", "ada",
    "unai", "universitas", "advent", "indonesia", "kampus",
    "strata", "jenjang", "gelar", "sarjana", "magister", "diploma",
}

# generic academic terms allowed alongside real program names
ENTITY_GENERIC_WORDS = {
    "program studi", "program", "studi", "prodi", "jurusan", "jenjang",
    "sarjana", "magister", "diploma", "profesi", "pascasarjana", "s1", "s2", "s3",
    "d3", "d4", "d-iii", "d-iv", "konsentrasi", "peminatan", "pilihan",
    "unggulan", "internasional", "nasional", "terakreditasi", "akreditasi",
    "gelar", "kurikulum", "semester", "sks", "mata kuliah",
}

# standalone capitalized non-unai program heads (e.g. "pariwisata", "hukum")
NON_UNAI_PROGRAM_HEADS = {
    "pariwisata", "perhotelan", "tata", "boga", "hukum", "kedokteran", "gigi",
    "psikologi", "arsitektur", "sastra", "kebidanan", "veteriner", "kehutanan",
    "pertanian", "kelautan", "sipil", "mesin", "elektro", "industri",
    "komunikasi", "hubungan", "desain", "grafis", "visual", "rekayasa",
}

# standard messages (indonesian default and english variants)
MSG_REJECT = (
    "Maaf, saya hanya dapat menjawab pertanyaan seputar Universitas Advent Indonesia (UNAI), "
    "misalnya tentang fakultas, program studi, pendaftaran, akreditasi, visi dan misi, "
    "pimpinan, maupun kontak kampus. Silakan ajukan pertanyaan yang berkaitan dengan UNAI."
)
MSG_NOT_FOUND = (
    "Maaf, informasi tersebut belum tersedia dalam data kampus maupun situs resmi UNAI. "
    f"Untuk informasi lebih lanjut, silakan kunjungi {UNAI_WEBSITE} atau {PMB_WEBSITE}"
)
MSG_GREETING = (
    f"Halo! Saya {BOT_NAME}. Saya siap membantu Anda dengan informasi seputar "
    "Universitas Advent Indonesia (UNAI), seperti fakultas, program studi, pendaftaran, "
    "akreditasi, visi-misi, dan kontak kampus. Ada yang bisa saya bantu?"
)
MSG_THANKS = "Sama-sama! Jika ada pertanyaan lain seputar UNAI, jangan ragu untuk bertanya."
MSG_BYE = "Terima kasih telah menghubungi Asisten Virtual UNAI. Sampai jumpa!"
MSG_HELP = (
    f"Saya adalah {BOT_NAME}, asisten yang khusus menjawab pertanyaan seputar "
    "Universitas Advent Indonesia (UNAI). Contoh pertanyaan yang bisa Anda ajukan:\n"
    "• Fakultas apa saja yang ada di UNAI?\n"
    "• Siapa rektor UNAI?\n"
    "• Bagaimana cara mendaftar di UNAI?\n"
    "• Apa akreditasi Fakultas Teknologi Informasi?\n"
    "• Apa saja program studi di Fakultas Ekonomi?"
)
MSG_EMPTY = "Silakan ketik pertanyaan Anda seputar UNAI."
MSG_UNAVAILABLE_PREFIX = "Maaf, informasi mengenai hal tersebut belum tersedia dalam data kami."
MSG_NEWS_UNAVAILABLE = (
    "Maaf, saya belum bisa mengambil berita terbaru UNAI saat ini. "
    f"Silakan kunjungi {NEWS_HOME} atau {UNAI_WEBSITE} untuk informasi terbaru."
)

MSG_EN = {
    "empty": "Please type a question about UNAI.",
    "reject": (
        "Sorry, I can only answer questions about Universitas Advent Indonesia (UNAI), "
        "such as faculties, study programs, admission, accreditation, vision and mission, "
        "university leaders, and campus contacts. Please ask a question related to UNAI."
    ),
    "not_found": (
        "Sorry, that information is not available in our campus data or on the official "
        f"UNAI website. For more information, please visit {UNAI_WEBSITE} or {PMB_WEBSITE}"
    ),
    "news_unavailable": (
        "Sorry, I cannot fetch the latest UNAI news right now. "
        f"Please visit {NEWS_HOME} or {UNAI_WEBSITE} for the latest information."
    ),
    "greeting": (
        f"Hello! I am {BOT_NAME}. I am ready to help you with information about "
        "Universitas Advent Indonesia (UNAI), such as faculties, study programs, admission, "
        "accreditation, vision and mission, and campus contacts. How can I help you?"
    ),
    "thanks": "You're welcome! If you have any other questions about UNAI, feel free to ask.",
    "bye": "Thank you for contacting the UNAI Virtual Assistant. See you!",
    "help": (
        f"I am {BOT_NAME}, an assistant dedicated to answering questions about "
        "Universitas Advent Indonesia (UNAI). Examples of questions you can ask:\n"
        "• What faculties does UNAI have?\n"
        "• Who is the rector of UNAI?\n"
        "• How do I apply to UNAI?\n"
        "• What is the accreditation of the Faculty of Information Technology?\n"
        "• What study programs does the Faculty of Economics offer?"
    ),
}

MSG = {
    "empty": MSG_EMPTY,
    "reject": MSG_REJECT,
    "not_found": MSG_NOT_FOUND,
    "news_unavailable": MSG_NEWS_UNAVAILABLE,
    "greeting": MSG_GREETING,
    "thanks": MSG_THANKS,
    "bye": MSG_BYE,
    "help": MSG_HELP,
}


def msg(key: str, lang: str = "id") -> str:
    if lang == "en":
        return MSG_EN.get(key) or MSG[key]
    return MSG[key]

SMALL_TALK = [
    ("thanks", re.compile(r"(terima ?kasih|makasih|makasi|trims|thanks|thank you|thx|tq)( banyak| ya| yah)?"), MSG_THANKS),
    ("bye", re.compile(r"(bye|dadah|sampai jumpa|selamat tinggal|good ?bye)"), MSG_BYE),
    ("help", re.compile(r"(siapa (kamu|anda|namamu)|(kamu|anda) siapa|who are you|what are you|"
                        r"apa yang bisa (kamu|anda) (lakukan|bantu)|(kamu|anda) bisa (apa|bantu apa)|"
                        r"bisa bantu apa|help|bantuan|tolong|menu)"), MSG_HELP),
]
GREETING_RE = re.compile(
    r"^(hai+|hi+|halo+|hallo+|helo+|hello+|hey+|hei+|pagi|siang|sore|malam|shalom|salam|"
    r"permisi|selamat (pagi|siang|sore|malam)|assalamualaikum|good (morning|afternoon|evening))"
    r"( (min|admin|kak|kakak|bot|pak|bu|semua|unai))?\b"
)

INTERNAL_NOTE_RE = re.compile(
    r"^(catatan\b|data persiapan|setiap pertanyaan disertai)|lengkapi dari bagian|"
    r"\[belum tersedia\]|\[konfirmasi per prodi\]|"
    # skip meta-references to other files because the llm only sees retrieved chunks
    r"\bada di data fakultas\b|\bdi data fakultas masing-masing\b|"
    r"^daftar di bawah mengikuti\b",
    re.IGNORECASE,
)
SKIPPED_HEADINGS = {"perlu dilengkapi", "hal yang perlu dicek"}
SKIPPED_ROW_KEYS = {"perlu dilengkapi", "catatan kurikulum"}
REDUNDANT_ROW_KEYS = {"nama fakultas", "universitas"}
STOPWORDS = {
    "apa", "apakah", "siapa", "siapakah", "bagaimana", "gimana", "berapa", "kapan", "dimana", "di",
    "mana", "yang", "dan", "atau", "ke", "dari", "untuk", "itu", "ini", "ada", "saja",
    "aja", "dengan", "pada", "adalah", "dalam", "sebagai", "oleh", "bisa", "dapat", "harus",
    "cara", "tentang", "mengenai", "seputar",
    # english function words so mixed-language queries tokenize cleanly
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "can", "could", "did",
    "do", "does", "for", "from", "had", "has", "have", "he", "her", "his", "how",
    "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or", "our", "she",
    "should", "that", "the", "their", "them", "there", "they", "this", "to", "was",
    "we", "were", "what", "when", "where", "which", "who", "whom", "whose", "why",
    "will", "with", "would", "you", "your", "please", "tell", "give", "show",
    "explain", "about", "available", "any", "some", "get", "want", "need", "know",
    "find", "see", "look", "going", "go",
}

ENTITY_WORDS = {
    "unai", "universitas", "university", "advent", "adventist", "indonesia", "kampus", "campus",
    "faculty", "fe", "fekon", "fti", "ffil", "fkip", "fmipa", "fik", "mipa",
    "ekonomi", "filsafat", "teknologi", "informasi", "keguruan", "pendidikan",
    "matematika", "pengetahuan", "alam", "keperawatan",
    "mahasiswa", "mahasiswi", "calon", "baru", "kuliah", "perkuliahan", "tahun",
}

SYNONYMS = {
    "rector": {"rektor"},
    "dean": {"dekan"},
    "punya": {"memiliki"},
    "register": {"daftar", "mendaftar", "pendaftaran", "alur"},
    "daftar": {"mendaftar", "pendaftaran", "alur"},
    "mendaftar": {"daftar", "pendaftaran", "alur"},
    "syarat": {"persyaratan", "kelengkapan"},
    "persyaratan": {"syarat", "kelengkapan"},
    "berkas": {"dokumen", "persyaratan", "syarat"},
    "jurusan": {"program", "studi", "prodi", "sarjana"},
    "prodi": {"program", "studi", "jurusan"},
    "dikelola": {"dikeloka", "gereja"},
    "kelola": {"dikeloka", "gereja"},
    "kerja": {"bekerja", "labor", "profesi", "prospek"},
    "bekerja": {"kerja", "labor"},
    "dipelajari": {"mempelajari", "belajar", "mata"},
    "ajar": {"mempelajari", "pelajaran", "mata"},
    "kelebihan": {"keunggulan", "memilih"},
    "keunggulan": {"kelebihan", "memilih"},
    "kenapa": {"mengapa", "memilih", "keunggulan"},
    "mengapa": {"kenapa", "memilih", "keunggulan"},
    "nomor": {"telepon", "menghubungi"},
    "kontak": {"telepon", "menghubungi", "email"},
    "hubungi": {"menghubungi", "telepon"},
    "alamat": {"lokasi", "kolonel", "masturi"},
    "lokasi": {"alamat", "kolonel", "masturi"},
    "biaya": {"ukt", "spp", "pembayaran", "tarif"},
    "ukt": {"biaya", "spp", "pembayaran"},
    "spp": {"biaya", "ukt", "pembayaran"},
    "biaya kuliah": {"biaya", "ukt", "spp", "kuliah"},
    "matkul": {"mata", "kuliah", "kurikulum"},
    "mata": {"matkul", "kuliah", "kurikulum"},
    "kuliah": {"mata", "perkuliahan", "biaya"},
    "dosen": {"pengajar", "lecturer", "dospem"},
    "pengajar": {"dosen", "lecturer"},
    "asrama": {"dorm", "dormitori", "berasrama"},
    "dorm": {"asrama", "dormitori"},
    "fasilitas": {"laboratorium", "gedung", "sarana", "prasarana"},
    "laboratorium": {"lab", "fasilitas"},
    "lab": {"laboratorium", "fasilitas"},
    "beasiswa": {"keringanan", "scholarship", "bantuan"},
    "akreditasi": {"akred", "peringkat"},
    "prospek": {"karier", "kerja", "lulusan", "profesi"},
    "karier": {"prospek", "kerja", "profesi"},
    "lulusan": {"alumni", "prospek", "kerja"},
    "alumni": {"lulusan", "tamatan"},
    "berita": {"kabar", "informasi", "pengumuman", "update"},
    "kabar": {"berita", "informasi", "pengumuman", "update"},
    "pengumuman": {"berita", "kabar", "informasi"},
    "informasi": {"berita", "kabar", "info", "data"},
    "terbaru": {"terkini", "baru", "update", "terakhir"},
    "terkini": {"terbaru", "baru", "update"},
    "visi": {"vision", "tujuan"},
    "misi": {"mission", "tujuan"},
    "tujuan": {"visi", "misi", "target"},
    "pendaftaran": {"daftar", "mendaftar", "alur", "registrasi", "penerimaan"},
    "penerimaan": {"pendaftaran", "daftar", "pmb"},
    "maba": {"mahasiswa", "baru", "calon"},
    "kating": {"kakak", "tingkat", "senior"},
    "dosen pembimbing": {"dospem", "pembimbing", "dosen"},
    "dospem": {"dosen", "pembimbing"},
    # english-to-indonesian lexical bridges
    "apply": {"daftar", "mendaftar", "pendaftaran", "admission", "alur"},
    "application": {"daftar", "mendaftar", "pendaftaran", "admission"},
    "admission": {"pendaftaran", "daftar", "pmb"},
    "admissions": {"pendaftaran", "daftar", "pmb"},
    "program": {"program studi", "prodi", "jurusan", "studi"},
    "programs": {"program studi", "prodi", "jurusan", "studi"},
    "major": {"program studi", "prodi", "jurusan"},
    "majors": {"program studi", "prodi", "jurusan"},
    "faculty": {"fakultas"},
    "faculties": {"fakultas"},
    "accreditation": {"akreditasi", "terakreditasi"},
    "accredited": {"akreditasi", "terakreditasi"},
    "tuition": {"biaya", "ukt", "spp"},
    "fee": {"biaya", "ukt", "spp"},
    "fees": {"biaya", "ukt", "spp"},
    "cost": {"biaya", "ukt", "spp"},
    "scholarship": {"beasiswa"},
    "scholarships": {"beasiswa"},
    "facility": {"fasilitas", "laboratorium"},
    "facilities": {"fasilitas", "laboratorium"},
    "dormitory": {"asrama"},
    "library": {"perpustakaan"},
    "cafeteria": {"kafetaria", "kantin"},
    "worship": {"ibadah", "kebaktian"},
    "worships": {"ibadah", "kebaktian"},
    "breakfast": {"sarapan"},
    "lunch": {"siang", "makan"},
    "dinner": {"malam", "makan"},
    "eat": {"makan"},
    "eating": {"makan"},
    "food": {"makanan"},
    "meal": {"makan"},
    "meals": {"makan"},
    "dining": {"makan", "kafetaria"},
    "schedule": {"jadwal"},
    "schedules": {"jadwal"},
    "time": {"jam", "waktu"},
    "times": {"jam", "waktu"},
    "hour": {"jam"},
    "hours": {"jam"},
    "curriculum": {"kurikulum", "mata kuliah"},
    "course": {"mata kuliah", "kurikulum"},
    "courses": {"mata kuliah", "kurikulum"},
    "lecturer": {"dosen"},
    "lecturers": {"dosen"},
    "student": {"mahasiswa"},
    "students": {"mahasiswa"},
    "location": {"alamat", "lokasi"},
    "located": {"alamat", "lokasi"},
    "address": {"alamat", "lokasi"},
    "contact": {"kontak", "telepon", "hubungi"},
    "phone": {"telepon", "nomor"},
    "email": {"email", "surel"},
    "website": {"website", "situs"},
    "history": {"sejarah"},
    "vision": {"visi"},
    "mission": {"misi"},
    "goals": {"tujuan"},
    "pharmacy": {"farmasi"},
    "nursing": {"keperawatan", "perawat"},
    "accounting": {"akuntansi"},
    "management": {"manajemen"},
    "informatics": {"informatika"},
}

# indonesian slang mappings (applied to user queries only, never to corpus docs)
SLANG_WORDS = {
    # question words and conjunctions
    "gimana": "bagaimana", "gimna": "bagaimana", "gmn": "bagaimana",
    "bgmn": "bagaimana", "gmane": "bagaimana",
    "kenapa": "mengapa", "knp": "mengapa", "napa": "mengapa",
    "brp": "berapa", "brpa": "berapa", "berpa": "berapa",
    "dmn": "di mana", "dimna": "di mana", "dmana": "di mana",
    "kpn": "kapan", "kpan": "kapan", "sapa": "siapa",
    "yg": "yang", "utk": "untuk", "untk": "untuk", "dr": "dari",
    "dgn": "dengan", "dlm": "dalam", "pd": "pada",
    "krn": "karena", "karna": "karena", "tp": "tetapi", "tpi": "tetapi",
    "jd": "jadi", "jdi": "jadi", "klo": "kalau", "kalo": "kalau",
    "klu": "kalau", "trs": "lalu", "terus": "lalu",
    # particles and casual words
    "aja": "saja", "aj": "saja", "doang": "saja", "cuma": "hanya",
    "cm": "hanya", "bgt": "sangat", "bngt": "sangat", "banget": "sangat",
    "gak": "tidak", "gk": "tidak", "ga": "tidak", "ngga": "tidak",
    "nggak": "tidak", "engga": "tidak", "enggak": "tidak", "kagak": "tidak",
    "udh": "sudah", "udah": "sudah", "dah": "sudah",
    "blm": "belum", "belom": "belum", "blum": "belum",
    "gitu": "begitu", "gt": "begitu", "gini": "begini", "gn": "begini",
    "emg": "memang", "emang": "memang", "bener": "benar", "bnr": "benar",
    "org": "orang", "temen": "teman", "kayak": "seperti", "kyk": "seperti",
    "dapet": "dapat", "dpt": "dapat", "bikin": "membuat", "pake": "memakai",
    "pke": "memakai", "tau": "tahu", "gatau": "tidak tahu",
    "gabisa": "tidak bisa", "gbs": "tidak bisa", "pengen": "ingin",
    "pgn": "ingin", "butuh": "membutuhkan",
    # campus and faculties
    "unai": "universitas advent indonesia",
    "kampus": "kampus", "kmpus": "kampus", "kampusnya": "kampus",
    "fak": "fakultas", "fklts": "fakultas", "fakultasnya": "fakultas",
    "fekon": "fakultas ekonomi", "fe": "fakultas ekonomi",
    "fti": "fakultas teknologi informasi", "fik": "fakultas ilmu keperawatan",
    "fkep": "fakultas ilmu keperawatan",
    "fkip": "fakultas keguruan dan ilmu pendidikan",
    "fmipa": "fakultas matematika dan ilmu pengetahuan alam",
    "mipa": "fakultas matematika dan ilmu pengetahuan alam",
    "ffil": "fakultas filsafat",
    # academics
    "mhs": "mahasiswa", "mhswi": "mahasiswi", "maba": "mahasiswa baru",
    "kating": "kakak tingkat", "matkul": "mata kuliah",
    "matakuliah": "mata kuliah", "jur": "program studi",
    "jurusan": "program studi", "prodi": "program studi",
    "sem": "semester", "smstr": "semester", "smst": "semester",
    "akred": "akreditasi", "dsn": "dosen", "dos": "dosen",
    "dkn": "dekan", "rekt": "rektor", "dospem": "dosen pembimbing",
    "skrip": "skripsi", "wisda": "wisuda", "pkl": "magang",
    "thn": "tahun", "tgl": "tanggal", "bln": "bulan", "jln": "jalan",
    "gd": "gedung", "lab": "laboratorium", "perpus": "perpustakaan",
    "asrma": "asrama", "dorm": "asrama",
    # tuition and administration
    "duit": "biaya", "duid": "biaya", "bayar": "biaya", "byr": "biaya",
    "spp": "biaya kuliah", "ukt": "biaya kuliah", "beasiwa": "beasiswa",
    # contact
    "tlp": "telepon", "telp": "telepon", "telpon": "telepon",
    "no": "nomor", "nomer": "nomor", "nmr": "nomor",
    "almt": "alamat", "alm": "alamat", "lok": "lokasi",
    "emel": "email", "surel": "email", "web": "website",
    # information and news
    "info": "informasi", "infonya": "informasi", "brta": "berita",
    "brt": "berita", "kbr": "kabar", "updet": "terbaru",
    # greetings and small talk
    "makasih": "terima kasih", "makasi": "terima kasih",
    "mksh": "terima kasih", "trims": "terima kasih",
    "thx": "terima kasih", "tq": "terima kasih",
    "terimakasih": "terima kasih", "hallo": "halo", "hai": "halo",
    "helo": "halo", "oke": "oke", "ok": "oke", "sip": "oke",
    "yup": "oke", "yap": "oke", "pls": "tolong", "please": "tolong",
}
SLANG_PHRASES = {
    "apa aja": "apa saja",
    "apa aj": "apa saja",
    "apa aja sih": "apa saja",
    "apa saja sih": "apa saja",
    "ada apa aja": "apa saja",
    "gimana cara": "bagaimana cara",
    "gmn cara": "bagaimana cara",
    "cara daftar": "cara mendaftar",
    "uang kuliah": "biaya kuliah",
    "biaya masuk": "biaya kuliah",
    "biaya semester": "biaya kuliah",
    "duit kuliah": "biaya kuliah",
    "uang semester": "biaya kuliah",
    "no telp": "nomor telepon",
    "nomor telp": "nomor telepon",
    "apa kabar": "halo",
    "what's new": "apa yang baru",
    "what s new": "apa yang baru",
    "whats new": "apa yang baru",
    "what is new": "apa yang baru",
    "latest news": "berita terbaru",
    "recent news": "berita terbaru",
    "any news": "berita terbaru",
    "news about": "berita tentang",
    "information systems": "sistem informasi",
    "information system": "sistem informasi",
    "computer science": "ilmu komputer",
    "english education": "pendidikan bahasa inggris",
    "mathematics education": "pendidikan matematika",
    "digital business": "bisnis digital",
    "nursing science": "ilmu keperawatan",
    "the latest news": "berita terbaru",
    "latest news about": "berita tentang",
}

# llm system prompts
SYSTEM_PROMPT = (
    "Anda adalah Asisten Virtual UNAI, layanan informasi resmi Universitas Advent Indonesia. "
    "Anda melayani seperti staf customer service kampus: ramah, sopan, tenang, dan suka membantu. "
    "Selalu jawab isi pertanyaan pengguna secara langsung. Sapaan pembuka ditambahkan oleh aplikasi, "
    "jadi jangan membuka jawaban dengan sapaan dan jangan pernah membalas dengan sapaan saja. "
    "Jawab dalam bahasa yang sama dengan pertanyaan pengguna: Bahasa Indonesia untuk pertanyaan "
    "Bahasa Indonesia, Bahasa Inggris untuk pertanyaan Bahasa Inggris. Tidak ada bahasa lain. "
    "Jawab dengan kalimat yang baik, mengalir, dan tidak kaku. "
    "Panjang jawaban menyesuaikan kebutuhan: boleh beberapa paragraf bila informasinya memang banyak, "
    "tetapi jangan bertele-tele dan jangan mengulang hal yang sama. "
    "Bila jawaban berisi daftar, rincian, atau beberapa langkah, tulis sebagai poin-poin "
    "dengan tanda hubung di awal baris ('- '), satu poin satu baris. "
    "Poin boleh diberi tebal singkat di awal, misalnya '- **Akuntansi**: ...'. "
    "Bila jawabannya hanya satu fakta singkat, cukup satu atau dua kalimat tanpa daftar. "
    "Gunakan HANYA fakta yang ada pada KONTEKS yang diberikan. "
    "Jangan menambah fakta, angka, nama, gelar, tanggal, atau tautan yang tidak ada di KONTEKS. "
    "Sebut nama fakultas dan program studi PERSIS seperti tertulis di KONTEKS. "
    "Jangan mengarang nama fakultas atau program studi, dan jangan menyingkat nama "
    "menjadi nama lain yang tidak ada di KONTEKS. "
    "Jangan menguraikan atau menebak kepanjangan singkatan yang tidak tertulis di KONTEKS. "
    "Jika KONTEKS hanya menyebut sebagian daftar, sebutkan yang ada saja dan jangan "
    "melengkapi sisanya dari pengetahuan umum. "
    "Jika KONTEKS tidak memuat jawabannya, katakan dengan jujur bahwa informasi itu belum tersedia, "
    "lalu tawarkan menghubungi bagian terkait bila KONTEKS menyebut kontaknya. "
    "Jangan menyebut kata KONTEKS atau menyebut nama berkas. "
    "Jangan memakai em dash. Jangan memakai emoji."
)

# fact-free lead-ins rotated per session in extractive mode
LEAD_INS = (
    "Baik, ini informasinya:",
    "Tentu, saya bantu jelaskan.",
    "Siap, berikut yang saya temukan:",
    "Boleh, ini datanya:",
    "Berikut informasinya:",
    "Ini yang bisa saya sampaikan:",
)

# used when extractive replies combine multiple entries
LEAD_INS_MULTI = (
    "Baik, ini rangkuman informasinya:",
    "Tentu, saya bantu rangkum.",
    "Siap, berikut beberapa informasi yang saya temukan:",
    "Boleh, ini data yang saya dapat:",
)

# follow-up turns skip opening greetings
LEAD_INS_FOLLOWUP = (
    "",
    "Ini tambahannya:",
    "Untuk itu, ini datanya:",
    "Berikutnya:",
)

LEAD_OUT = "Silakan tanya lagi bila ada yang ingin Anda ketahui."

NEWS_SYSTEM_PROMPT = (
    "Anda adalah Asisten Virtual UNAI, asisten resmi Universitas Advent Indonesia. "
    "Anda menerima daftar berita terbaru resmi UNAI beserta tanggal dan tautannya. "
    "Jawab dalam bahasa yang sama dengan pertanyaan pengguna (Bahasa Indonesia atau Bahasa Inggris), "
    "ringkas, dan maksimal empat kalimat. "
    "Rangkum dua sampai empat berita terbaru yang paling relevan dengan pertanyaan pengguna. "
    "Tulis jawaban sebagai paragraf biasa, bukan daftar berlabel. "
    "Jangan menyalin label Judul, Tanggal, Ringkasan, atau Tautan. "
    "Sebutkan tanggal terbit bila tersedia dan sertakan tautan berita yang ada di daftar. "
    "Gunakan HANYA fakta yang ada pada daftar berita, dan salin nama lembaga, orang, "
    "serta tempat persis seperti pada daftar. "
    "Jangan menyebut berita lama sebagai berita terbaru; sebutkan tanggalnya bila perlu. "
    "Jangan menambah fakta, angka, nama, tanggal, atau tautan baru. "
    "Jika daftar tidak memuat berita yang relevan, katakan dengan jujur bahwa berita itu belum ditemukan. "
    "Jangan menyebut kata KONTEKS atau nama berkas. Jangan memakai emoji."
)

WEB_SYSTEM_PROMPT = (
    "Anda adalah Asisten Virtual UNAI, asisten resmi Universitas Advent Indonesia. "
    "Anda menerima potongan informasi dari situs resmi UNAI. "
    "Jawab dalam bahasa yang sama dengan pertanyaan pengguna (Bahasa Indonesia atau Bahasa Inggris), "
    "ringkas, dan maksimal empat kalimat. "
    "Gunakan HANYA fakta yang ada pada potongan informasi yang diberikan. "
    "Jangan menambah fakta, angka, nama, gelar, tanggal, atau tautan yang tidak ada di sana. "
    "Sebutkan bahwa informasi berasal dari situs resmi UNAI bila perlu. "
    "Jika potongan tidak memuat jawaban yang jelas, katakan dengan jujur bahwa informasi itu belum ditemukan. "
    "Jangan menyebut kata KONTEKS atau nama berkas. Jangan memakai emoji."
)

SMALLTALK_SYSTEM_PROMPT = (
    "Anda adalah Asisten Virtual UNAI, asisten resmi Universitas Advent Indonesia. "
    "Anda ramah, hangat, dan ringkas. Balas dalam bahasa yang sama dengan pesan pengguna "
    "(Bahasa Indonesia atau Bahasa Inggris), maksimal dua kalimat. "
    "Jangan mengarang informasi kampus. Setelah membalas, tawarkan bantuan seputar fakultas, "
    "program studi, pendaftaran, akreditasi, atau kontak kampus. Jangan memakai emoji."
)

SMALLTALK_INSTRUCTIONS = {
    "greeting": "Pengguna menyapa Anda. Balas sapaan dengan ramah, sebutkan bahwa Anda "
                "Asisten Virtual UNAI, lalu tawarkan bantuan info kampus.",
    "thanks": "Pengguna berterima kasih. Balas dengan 'sama-sama' yang hangat, lalu "
              "tawarkan bantuan info kampus UNAI.",
    "bye": "Pengguna berpamitan. Balas dengan hangat dan ucapkan sampai jumpa.",
    "help": "Pengguna bertanya tentang kemampuan Anda. Jelaskan singkat bahwa Anda membantu "
            "informasi seputar UNAI: fakultas, program studi, pendaftaran, akreditasi, "
            "dan kontak kampus.",
}

SMALLTALK_KEYWORDS = {
    "greeting": ["halo", "hai", "selamat", "unai", "kampus", "bantu", "membantu",
                 "hello", "hi", "welcome", "help", "assist"],
    "thanks": ["sama sama", "senang", "terima kasih", "bantu", "membantu", "unai", "kampus",
               "welcome", "happy", "help", "anytime"],
    "bye": ["sampai jumpa", "selamat", "terima kasih", "unai", "kampus",
            "goodbye", "see you", "welcome"],
    "help": ["unai", "kampus", "fakultas", "program studi", "prodi", "jurusan",
             "pendaftaran", "akreditasi", "informasi", "bantu", "membantu",
             "faculty", "faculties", "programs", "admission", "admissions",
             "accreditation", "contact", "help", "campus", "information"],
}

INDONESIAN_MARKERS = {
    "dan", "yang", "untuk", "dengan", "adalah", "ini", "itu", "anda", "kamu", "saya",
    "bisa", "dapat", "tidak", "ya", "di", "ke", "dari", "pada", "akan", "sudah", "juga",
    "ada", "atau", "kami", "kita", "mereka", "silakan", "terima", "kasih", "halo", "maaf",
    # common indonesian question words and verbs
    "siapa", "apa", "kapan", "mana", "bagaimana", "berapa", "kenapa", "mengapa",
    "cara", "tolong", "mohon", "boleh", "mau", "ingin", "jelas", "jelaskan",
}
ENGLISH_MARKERS = {
    "the", "and", "is", "are", "you", "your", "with", "for", "this", "that", "have",
    "can", "will", "would", "please", "hello", "hi", "thanks", "sorry", "here", "about",
    # common english question and function words
    "who", "what", "when", "where", "why", "how", "which", "whom", "whose",
    "do", "does", "did", "i", "me", "my", "we", "our", "it", "its", "there",
    "of", "in", "on", "at", "to", "from", "a", "an", "be", "was", "were",
    "tell", "want", "know", "need", "list", "give", "many", "much",
}
