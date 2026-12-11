// mobile menu toggle
const menuBtn = document.getElementById("menuToggle");
const nav = document.getElementById("mainNav");
menuBtn.addEventListener("click", () => {
  const open = nav.classList.toggle("open");
  menuBtn.setAttribute("aria-expanded", String(open));
});

// sidebar accordion toggle
document.querySelectorAll(".group button").forEach((btn) => {
  btn.addEventListener("click", () => {
    const group = btn.parentElement;
    const open = group.dataset.open === "true";
    group.dataset.open = String(!open);
    btn.setAttribute("aria-expanded", String(!open));
  });
});

// youtube embed with thumbnail fallback
const box = document.getElementById("videoBox");
const videoId = box.dataset.id;

function showThumb() {
  box.innerHTML =
    '<a class="video-thumb" href="https://www.youtube.com/watch?v=' +
    videoId +
    '" target="_blank" rel="noopener"><img src="https://img.youtube.com/vi/' +
    videoId +
    '/hqdefault.jpg" alt="Video profil kampus"><span class="play">▶</span></a>';
}

if (location.protocol === "file:") {
  // youtube iframe api rejects file:// origins; use thumbnail fallback
  showThumb();
} else {
  // youtube iframe api sends the page origin automatically
  box.innerHTML = '<div id="ytPlayer"></div>';
  const tag = document.createElement("script");
  tag.src = "https://www.youtube.com/iframe_api";
  document.head.appendChild(tag);
  window.onYouTubeIframeAPIReady = function () {
    new YT.Player("ytPlayer", {
      videoId: videoId,
      width: "100%",
      height: "100%",
      playerVars: { origin: location.origin, rel: 0, playsinline: 1 },
      events: { onError: showThumb },
    });
  };
}

// virtual assistant widget
const aiBox = document.getElementById("aiBox");
const aiOpen = document.getElementById("aiOpen");
const aiClose = document.getElementById("aiClose");
const aiForm = document.getElementById("aiForm");
const aiText = document.getElementById("aiText");
const aiBody = document.getElementById("aiBody");
const aiSend = document.getElementById("aiSend");
const aiMic = document.getElementById("aiMic");
const aiStatus = document.getElementById("aiStatus");
const aiStatusText = document.getElementById("aiStatusText");
const aiSuggest = document.getElementById("aiSuggest");

// use relative api paths when served by app.py on port 8000; target localhost otherwise
const AI_BASE =
  location.protocol === "http:" && location.port === "8000"
    ? ""
    : "http://127.0.0.1:8000";
const AI_API = AI_BASE + "/api/chat";
const AI_STATUS = AI_BASE + "/api/status";

const GREETING =
  "Halo! Saya Asisten Virtual UNAI. Silakan tanyakan seputar Universitas Advent Indonesia, " +
  "misalnya fakultas, program studi, pendaftaran, akreditasi, atau kontak kampus.";

const SUGGESTIONS = [
  "Apa berita terbaru UNAI?",
  "Fakultas apa saja yang ada di UNAI?",
  "Siapa dekan Fakultas Teknologi Informasi?",
  "Apa akreditasi prodi Farmasi?",
  "Bagaimana cara mendaftar di UNAI?",
];

// per-tab session id so the backend remembers conversation context (e.g. last faculty)
let aiSession = "";
try {
  aiSession = sessionStorage.getItem("unaiSession") || "";
} catch (err) {
  aiSession = "";
}
if (!aiSession) {
  aiSession = Math.random().toString(36).slice(2) + Date.now().toString(36);
  try {
    sessionStorage.setItem("unaiSession", aiSession);
  } catch (err) {
    // storage blocked; keep the session id in memory for this page load
  }
}

// escape html first, then render **bold** and clickable urls
function formatInline(raw) {
  const esc = String(raw)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
  return esc
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(
      /(https?:\/\/[^\s<)]+[^\s<.,)])/g,
      '<a href="$1" target="_blank" rel="noopener noreferrer">$1</a>'
    );
}

function formatReply(text) {
  const lines = String(text).replace(/\r\n/g, "\n").split("\n");
  const html = [];
  let list = null;
  let para = [];

  const closeList = () => {
    if (list) {
      html.push("<ul>" + list.join("") + "</ul>");
      list = null;
    }
  };
  const closePara = () => {
    if (para.length) {
      html.push("<p>" + para.join("<br>") + "</p>");
      para = [];
    }
  };

  lines.forEach((line) => {
    const trimmed = line.trim();

    const bullet = trimmed.match(/^[-*•]\s+(.*)$/);
    if (bullet) {
      closePara();
      if (!list) list = [];
      list.push("<li>" + formatInline(bullet[1]) + "</li>");
      return;
    }

    // merge indented sub-bullets into the preceding list item
    const sub = line.match(/^\s{2,}[-*•]\s+(.*)$/);
    if (sub && list && list.length) {
      const last = list.length - 1;
      list[last] = list[last].replace(
        /<\/li>$/,
        formatInline(sub[1]) + "</li>"
      );
      return;
    }

    closeList();

    if (!trimmed) {
      closePara();
      return;
    }

    // render standalone bold lines as subheadings
    if (/^\*\*[^*]+\*\*:?$/.test(trimmed)) {
      closePara();
      html.push("<p class=\"ai-head\">" + formatInline(trimmed) + "</p>");
      return;
    }

    para.push(formatInline(trimmed));
  });

  closeList();
  closePara();
  return html.join("");
}

function scrollBody() {
  aiBody.scrollTop = aiBody.scrollHeight;
}

function addMessage(text, who, meta, variant, scroll = true) {
  const row = document.createElement("div");
  row.className = "ai-row " + who;

  const bubble = document.createElement("div");
  bubble.className = "ai-msg " + who;
  if (variant) bubble.classList.add(variant);
  if (who === "bot") bubble.innerHTML = formatReply(text);
  else bubble.textContent = text;
  row.appendChild(bubble);

  if (meta) {
    const metaEl = document.createElement("div");
    metaEl.className = "ai-meta";
    metaEl.textContent = meta;
    row.appendChild(metaEl);
  }

  aiBody.appendChild(row);
  if (scroll) scrollBody();
  return row;
}

function addTyping() {
  const row = document.createElement("div");
  row.className = "ai-row bot";

  const bubble = document.createElement("div");
  bubble.className = "ai-msg bot";
  bubble.setAttribute("aria-label", "Asisten sedang mengetik");

  const dots = document.createElement("span");
  dots.className = "ai-typing";
  dots.innerHTML = "<span></span><span></span><span></span>";
  bubble.appendChild(dots);

  row.appendChild(bubble);
  aiBody.appendChild(row);
  scrollBody();
  return row;
}

function metaFor(data) {
  const parts = [];
  if (data.type === "news") {
    parts.push(
      data.mode === "ai"
        ? "Dijawab oleh model AI dari berita resmi UNAI"
        : "Ringkasan berita resmi UNAI"
    );
  } else if (data.type === "web") {
    parts.push(
      data.mode === "ai"
        ? "Dijawab oleh model AI dari situs resmi UNAI"
        : "Ringkasan dari situs resmi UNAI"
    );
  } else if (data.type === "answer" || data.type === "multi") {
    parts.push(
      data.mode === "ai" ? "Dijawab oleh model AI" : "Jawaban ringkas dari data kampus"
    );
  }
  if (Array.isArray(data.sources) && data.sources.length) {
    const names = data.sources.map((name) =>
      String(name).replace(/\.docx$/i, "").replace(/_/g, " ")
    );
    parts.push("Sumber: " + names.join(", "));
  }
  return parts.join(" | ");
}

function addError(question) {
  const row = addMessage(
    "Maaf, Asisten Virtual sedang tidak dapat dihubungi. Pastikan server chatbot " +
      "sudah berjalan (python chatbot/app.py) lalu coba lagi.",
    "bot",
    null,
    "error"
  );
  const retry = document.createElement("button");
  retry.type = "button";
  retry.className = "ai-retry";
  retry.textContent = "Coba lagi";
  retry.addEventListener("click", () => {
    row.remove();
    ask(question, { retry: true });
  });
  row.appendChild(retry);
}

let aiBusy = false;
let statusState = "loading";

async function ask(question, options) {
  const opts = options || {};
  const q = String(question || "").trim().slice(0, 500);
  if (!q || aiBusy) return;

  aiText.value = "";
  if (!opts.retry) addMessage(q, "user");
  hideSuggestions();

  aiBusy = true;
  aiSend.disabled = true;
  aiForm.setAttribute("aria-busy", "true");
  const typing = addTyping();

  try {
    const res = await fetch(AI_API, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: q, session_id: aiSession }),
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    typing.remove();
    if (!data.reply) throw new Error("Balasan kosong");
    addMessage(data.reply, "bot", metaFor(data));
    if (statusState === "offline") refreshStatus();
  } catch (err) {
    typing.remove();
    setStatus(
      "offline",
      "Server chatbot belum aktif",
      "Jalankan python chatbot/app.py lalu klik Coba lagi."
    );
    addError(q);
  } finally {
    aiBusy = false;
    aiSend.disabled = false;
    aiForm.removeAttribute("aria-busy");
    aiText.focus();
  }
}

// model status polling and suggestion chips
let statusTimer = null;

function setStatus(state, text, title) {
  statusState = state;
  aiStatus.dataset.state = state;
  aiStatusText.textContent = text;
  aiStatus.title = title || text;
}

function scheduleStatusPoll() {
  clearTimeout(statusTimer);
  if (statusState === "loading") {
    statusTimer = setTimeout(refreshStatus, 4000);
  }
}

async function refreshStatus() {
  try {
    const res = await fetch(AI_STATUS, { cache: "no-store" });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();
    const state = (data.generator && data.generator.state) || "error";
    if (state === "ready") {
      setStatus("ready", "Mode AI aktif", "Model generatif siap.");
    } else if (state === "loading" || state === "idle") {
      setStatus(
        "loading",
        "Menyiapkan model AI...",
        "Model sedang dimuat. Jawaban ringkas tetap tersedia."
      );
    } else {
      setStatus(
        "offline",
        "Mode ringkas aktif",
        "Model generatif tidak aktif. Jawaban diambil langsung dari data kampus."
      );
    }
  } catch (err) {
    setStatus(
      "offline",
      "Server chatbot belum aktif",
      "Jalankan python chatbot/app.py lalu buka kembali."
    );
  }
  scheduleStatusPoll();
}

function renderSuggestions() {
  SUGGESTIONS.forEach((question) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "ai-chip";
    chip.textContent = question;
    chip.addEventListener("click", () => ask(question));
    aiSuggest.appendChild(chip);
  });
}

function hideSuggestions() {
  aiSuggest.hidden = true;
}

// widget toggle and form submit
let aiGreeted = false;

function setAI(open) {
  aiBox.hidden = !open;
  aiOpen.setAttribute("aria-expanded", String(open));
  if (open) {
    if (!aiGreeted) {
      aiGreeted = true;
      addMessage(GREETING, "bot", null, null, false);
      aiSuggest.hidden = false;
      aiBody.scrollTop = 0;
    }
    refreshStatus();
    window.requestAnimationFrame(() => aiText.focus());
  } else {
    aiOpen.focus();
  }
}

aiOpen.addEventListener("click", () => setAI(aiBox.hidden));
aiClose.addEventListener("click", () => setAI(false));
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && !aiBox.hidden) setAI(false);
});

aiForm.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(aiText.value);
});

// route topbar search queries into the chat widget on enter
const siteSearch = document.querySelector(".search");
if (siteSearch) {
  siteSearch.addEventListener("keydown", (event) => {
    if (event.key !== "Enter") return;
    event.preventDefault();
    const query = siteSearch.value.trim();
    if (!query) return;
    siteSearch.value = "";
    siteSearch.blur();
    setAI(true);
    ask(query);
  });
}

// voice input via web speech api
const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
let micListening = false;
const micPlaceholder = aiText.placeholder;

function setMicListening(on) {
  micListening = on;
  aiMic.classList.toggle("listening", on);
  aiMic.setAttribute("aria-pressed", String(on));
  aiMic.setAttribute("aria-label", on ? "Berhenti mendengarkan" : "Tanya dengan suara");
  aiMic.title = on ? "Klik untuk berhenti" : "Tanya dengan suara";
}

function micNotice(text) {
  addMessage(text, "bot");
}

if (!SpeechRecognition) {
  aiMic.addEventListener("click", () => {
    micNotice(
      "Maaf, browser ini belum mendukung input suara. Silakan gunakan Chrome, Edge, " +
        "atau browser lain yang mendukung Web Speech API."
    );
  });
} else if (!window.isSecureContext) {
  aiMic.addEventListener("click", () => {
    micNotice(
      "Input suara hanya dapat dipakai melalui alamat aman (https atau http://127.0.0.1). " +
        "Buka website melalui server chatbot, lalu coba lagi."
    );
  });
} else {
  const recognition = new SpeechRecognition();
  recognition.lang = "id-ID";
  recognition.continuous = false;
  recognition.interimResults = true;
  recognition.maxAlternatives = 1;

  let finalTranscript = "";

  recognition.addEventListener("start", () => {
    finalTranscript = "";
    setMicListening(true);
    aiText.placeholder = "Mendengarkan... ucapkan pertanyaan Anda";
  });

  recognition.addEventListener("result", (event) => {
    let transcript = "";
    for (let i = 0; i < event.results.length; i += 1) {
      transcript += event.results[i][0].transcript;
    }
    transcript = transcript.trim();
    if (transcript) aiText.value = transcript;
    if (event.results[event.results.length - 1].isFinal) {
      finalTranscript = transcript;
    }
  });

  recognition.addEventListener("end", () => {
    setMicListening(false);
    aiText.placeholder = micPlaceholder;
    if (finalTranscript) {
      aiText.value = "";
      ask(finalTranscript);
    }
  });

  recognition.addEventListener("error", (event) => {
    setMicListening(false);
    aiText.placeholder = micPlaceholder;
    const reason = event.error || "";
    if (reason === "not-allowed" || reason === "service-not-allowed") {
      micNotice(
        "Izin mikrofon ditolak. Izinkan akses mikrofon di pengaturan browser, lalu coba lagi."
      );
    } else if (reason === "no-speech") {
      aiText.placeholder = "Tidak ada suara terdeteksi. Coba lagi.";
      setTimeout(() => {
        aiText.placeholder = micPlaceholder;
      }, 2500);
    } else if (reason === "network") {
      micNotice(
        "Layanan pengenalan suara tidak dapat dihubungi. Periksa koneksi internet lalu coba lagi."
      );
    } else if (reason === "audio-capture") {
      micNotice("Mikrofon tidak ditemukan. Pastikan perangkat mikrofon terpasang dan diizinkan.");
    }
  });

  aiMic.addEventListener("click", () => {
    if (aiBusy) return;
    if (micListening) {
      try {
        recognition.stop();
      } catch (err) {
        setMicListening(false);
      }
      return;
    }
    try {
      recognition.start();
      setMicListening(true);
    } catch (err) {
      setMicListening(false);
    }
  });
}

renderSuggestions();
refreshStatus();
