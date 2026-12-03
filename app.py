import os
import re
import base64
import json
import time
import uuid
import threading
import socket
import ipaddress
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse, urljoin
import requests
from bs4 import BeautifulSoup
from flask import Flask, request, jsonify, render_template_string
from google import genai
from google.genai import types

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB istek limiti

api_key = os.environ.get("GEMINI_API_KEY")
client = genai.Client(api_key=api_key) if api_key else None

STANDARD_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
]

PRO_MODELS = [
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-pro",
]

MAX_HISTORY_TOKENS = 850_000  # ~1.000.000 token bağlam penceresi için güvenli sohbet bütçesi
HISTORY = []

# ---- Sohbet kaydetme (kalıcı) ----
CHATS_FILE = os.environ.get(
    "CHATS_FILE",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "chats.json"),
)
CHATS_LOCK = threading.Lock()
CURRENT_CHAT_ID = None

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Webyapayzeka</title>
<style>
  * { box-sizing: border-box; font-family: Arial, sans-serif; }
  body {
    margin: 0; background: #0f172a; color: #f8fafc;
    display: flex; flex-direction: column; height: 100vh;
  }
  header {
    padding: 12px 16px; background: #1e293b; border-bottom: 1px solid #334155;
    display: flex; justify-content: space-between; align-items: center;
  }
  header h1 { margin: 0; font-size: 16px; }
  #chat {
    flex: 1; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 10px;
  }
  .msg {
    max-width: 85%; padding: 10px 12px; border-radius: 12px;
    white-space: pre-wrap; word-wrap: break-word; line-height: 1.4;
  }
  .user { align-self: flex-end; background: #2563eb; color: #fff; }
  .bot { align-self: flex-start; background: #1e293b; border: 1px solid #334155; }
  .meta { font-size: 11px; color: #94a3b8; margin-top: 6px; }
  #attachment-bar {
    display: none; padding: 6px 12px; background: #1e293b; border-top: 1px solid #334155;
    font-size: 12px; color: #cbd5e1; align-items: center; justify-content: space-between;
  }
  #plus-menu {
    display: none; position: fixed; bottom: 68px; left: 12px;
    background: #1e293b; border: 1px solid #475569; border-radius: 10px;
    padding: 6px; flex-direction: column; gap: 4px; z-index: 20;
  }
  #plus-menu button {
    background: #334155; color: #fff; border: none; padding: 8px 12px;
    border-radius: 8px; text-align: left; cursor: pointer; font-size: 13px;
  }
  footer {
    padding: 10px; background: #1e293b; border-top: 1px solid #334155;
    display: flex; gap: 8px; align-items: center;
  }
  .btn {
    border: none; border-radius: 8px; padding: 10px 12px; cursor: pointer;
    font-weight: bold; color: #fff; background: #334155;
  }
  .btn-plus { font-size: 18px; padding: 8px 13px; background: #0ea5e9; }
  .btn-send { background: #16a34a; }
  .btn-clear { background: #dc2626; }
  #prompt {
    flex: 1; padding: 10px; border-radius: 8px; border: 1px solid #475569;
    background: #0f172a; color: #fff; font-size: 14px;
  }

  /* ---- Kod blokları ve kopyalama ---- */
  .md-line { min-height: 1em; }
  .md-h { font-weight: bold; font-size: 16px; margin: 8px 0 4px 0; }
  .inline-code {
    background: #0b1220; border: 1px solid #334155; border-radius: 4px;
    padding: 0 5px; font-family: monospace; font-size: 13px;
  }
  .code-block {
    background: #0b1220; border: 1px solid #334155; border-radius: 8px;
    margin: 8px 0; overflow: hidden; white-space: normal; max-width: 100%;
  }
  .code-head {
    display: flex; justify-content: space-between; align-items: center;
    background: #1e293b; padding: 4px 8px; border-bottom: 1px solid #334155;
  }
  .code-lang { font-size: 12px; color: #94a3b8; }
  .code-copy {
    background: #0ea5e9; color: #fff; border: none; border-radius: 6px;
    padding: 4px 10px; font-size: 12px; font-weight: bold; cursor: pointer;
  }
  .code-block pre {
    margin: 0; padding: 10px; overflow-x: auto; white-space: pre;
    font-family: monospace; font-size: 13px; line-height: 1.4; color: #e2e8f0;
  }
  /* ---- Çoklu dosya etiketleri ---- */
  #attachment-list { display: flex; flex-wrap: wrap; gap: 6px; flex: 1; max-height: 90px; overflow-y: auto; }
  .att-chip {
    background: #334155; border-radius: 14px; padding: 4px 6px 4px 10px; font-size: 12px;
    display: inline-flex; align-items: center; gap: 6px; max-width: 100%;
  }
  .att-chip button {
    background: #dc2626; color: #fff; border: none; border-radius: 50%;
    width: 18px; height: 18px; font-size: 10px; cursor: pointer; padding: 0; line-height: 18px;
  }
  /* ---- Sohbet geçmişi paneli ---- */
  .btn-menu { background: #334155; font-size: 18px; padding: 6px 12px; margin-right: 10px; }
  .header-left { display: flex; align-items: center; }
  #sidebar-overlay {
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.55); z-index: 40;
  }
  #sidebar {
    position: fixed; top: 0; left: 0; bottom: 0; width: 82%; max-width: 320px;
    background: #1e293b; border-right: 1px solid #334155; z-index: 50;
    transform: translateX(-100%); transition: transform 0.2s ease;
    display: flex; flex-direction: column; padding: 16px;
  }
  #sidebar.open { transform: translateX(0); }
  #sidebar h2 { margin: 0 0 14px 0; font-size: 22px; }
  .side-item {
    display: block; width: 100%; text-align: left; background: transparent; color: #f8fafc;
    border: none; padding: 12px 8px; border-radius: 8px; font-size: 15px; cursor: pointer;
  }
  .side-item:hover { background: #334155; }
  .side-label { color: #94a3b8; font-size: 13px; margin: 18px 0 6px 8px; }
  #chat-list { flex: 1; overflow-y: auto; }
  .chat-row { display: flex; align-items: center; border-radius: 8px; }
  .chat-row.active { background: #334155; }
  .chat-row:hover { background: #334155; }
  .chat-row .chat-title {
    flex: 1; text-align: left; background: transparent; color: #f8fafc; border: none;
    padding: 12px 8px; font-size: 15px; cursor: pointer;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  .chat-row .chat-del {
    background: transparent; border: none; color: #94a3b8; font-size: 16px;
    padding: 8px 10px; cursor: pointer;
  }
  .chat-row .chat-del:hover { color: #f87171; }
  .empty-note { color: #94a3b8; font-size: 13px; padding: 8px; }
</style>
</head>
<body>
  <div id="sidebar-overlay" onclick="toggleSidebar()"></div>
  <aside id="sidebar">
    <h2>Webyapayzeka</h2>
    <button class="side-item" onclick="newChat()">✏️ Yeni sohbet</button>
    <div class="side-label">Son kullanılanlar</div>
    <div id="chat-list"></div>
  </aside>

  <header>
    <div class="header-left">
      <button class="btn btn-menu" onclick="toggleSidebar()">☰</button>
      <h1>Webyapayzeka</h1>
    </div>
    <button class="btn btn-clear" onclick="clearChat()">Temizle</button>
  </header>

  <div id="chat"></div>

  <div id="plus-menu">
    <button onclick="triggerInput('camera')">📷 Kamera</button>
    <button onclick="triggerInput('gallery')">🖼️ Galeri</button>
    <button onclick="triggerInput('file')">📄 Dosya</button>
  </div>

  <input type="file" id="input-camera" accept="image/*" capture="environment" style="display:none" onchange="handleFileSelect(event)" />
  <input type="file" id="input-gallery" accept="image/*" multiple style="display:none" onchange="handleFileSelect(event)" />
  <input type="file" id="input-file" accept=".pdf,.txt,.md,.csv,.json,.py,.html,.htm,.xml,.log,.js,.css,.yaml,.yml,.ini,.sql,.java,.c,.cpp,.cs,.php,.ts,application/pdf,text/plain" multiple style="display:none" onchange="handleFileSelect(event)" />

  <div id="attachment-bar">
    <div id="attachment-list"></div>
    <button class="btn" style="padding:4px 8px;font-size:11px;background:#dc2626;margin-left:8px" onclick="clearAttachment()">Hepsini kaldır</button>
  </div>

  <footer>
    <button class="btn btn-plus" onclick="togglePlusMenu()">+</button>
    <input type="text" id="prompt" placeholder="Mesajını veya linkini yaz..." onkeydown="if(event.key==='Enter') sendMsg()" />
    <button class="btn btn-send" onclick="sendMsg()">Gönder</button>
  </footer>

<script>
let attachedFiles = [];
const MAX_FILES = 20;
const MAX_TOTAL_BYTES = 25 * 1024 * 1024;

function togglePlusMenu() {
  const menu = document.getElementById("plus-menu");
  menu.style.display = (menu.style.display === "flex") ? "none" : "flex";
}

function triggerInput(kind) {
  document.getElementById("plus-menu").style.display = "none";
  document.getElementById("input-" + kind).click();
}

function clearAttachment() {
  attachedFiles = [];
  renderAttachments();
}

function removeAttachment(i) {
  attachedFiles.splice(i, 1);
  renderAttachments();
}

function renderAttachments() {
  const bar = document.getElementById("attachment-bar");
  const list = document.getElementById("attachment-list");
  list.innerHTML = "";
  if (!attachedFiles.length) { bar.style.display = "none"; return; }
  attachedFiles.forEach((f, i) => {
    const chip = document.createElement("span");
    chip.className = "att-chip";
    chip.textContent = f.name;
    const x = document.createElement("button");
    x.textContent = "✕";
    x.onclick = () => removeAttachment(i);
    chip.appendChild(x);
    list.appendChild(chip);
  });
  bar.style.display = "flex";
}

function readOneFile(file) {
  return new Promise((resolve) => {
    const lower = file.name.toLowerCase();
    const isPdf = file.type === "application/pdf" || lower.endsWith(".pdf");
    const isImage = file.type.startsWith("image/");
    const reader = new FileReader();
    reader.onerror = () => resolve(null);
    if (isPdf || isImage) {
      reader.onload = (e) => {
        const b64 = (e.target.result.split(",")[1]) || "";
        resolve({
          kind: isPdf ? "pdf" : "image",
          name: file.name,
          mime_type: isPdf ? "application/pdf" : (file.type || "image/jpeg"),
          data: b64,
          size: b64.length
        });
      };
      reader.readAsDataURL(file);
    } else {
      reader.onload = (e) => {
        const content = e.target.result;
        // UTF-8 değilse (ör. Windows-1254 Türkçe .txt) yedek kodlamayla tekrar oku
        if (content.indexOf(String.fromCharCode(0xFFFD)) !== -1) {
          const r2 = new FileReader();
          r2.onerror = () => resolve(null);
          r2.onload = (e2) => resolve({ kind: "text", name: file.name, text: e2.target.result, size: e2.target.result.length });
          r2.readAsText(file, "windows-1254");
        } else {
          resolve({ kind: "text", name: file.name, text: content, size: content.length });
        }
      };
      reader.readAsText(file, "UTF-8");
    }
  });
}

async function handleFileSelect(event) {
  const files = Array.from(event.target.files || []);
  event.target.value = "";
  if (!files.length) return;
  const results = await Promise.all(files.map(readOneFile));
  for (const r of results) {
    if (!r) continue;
    if (attachedFiles.length >= MAX_FILES) {
      alert("En fazla " + MAX_FILES + " dosya eklenebilir.");
      break;
    }
    const total = attachedFiles.reduce((a, f) => a + f.size, 0) + r.size;
    if (total > MAX_TOTAL_BYTES) {
      alert(r.name + " eklenemedi: toplam boyut sınırı (~25 MB) aşılıyor.");
      continue;
    }
    attachedFiles.push(r);
  }
  renderAttachments();
}

const NL = String.fromCharCode(10);

function fallbackCopy(text, done) {
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.focus();
  ta.select();
  try { document.execCommand("copy"); done(); } catch (_) { alert("Kopyalanamadı."); }
  document.body.removeChild(ta);
}

function copyText(text, btn) {
  const done = () => {
    btn.textContent = "✓ Kopyalandı";
    setTimeout(() => { btn.textContent = "📋 Kopyala"; }, 1500);
  };
  if (navigator.clipboard && window.isSecureContext) {
    navigator.clipboard.writeText(text).then(done).catch(() => fallbackCopy(text, done));
  } else {
    fallbackCopy(text, done);
  }
}

function addInline(parent, line) {
  let i = 0, buf = "";
  const flush = () => {
    if (buf) { parent.appendChild(document.createTextNode(buf)); buf = ""; }
  };
  while (i < line.length) {
    if (line.startsWith("**", i)) {
      const j = line.indexOf("**", i + 2);
      if (j > i + 2) {
        flush();
        const b = document.createElement("strong");
        b.textContent = line.slice(i + 2, j);
        parent.appendChild(b);
        i = j + 2;
        continue;
      }
    }
    if (line[i] === "`") {
      const j = line.indexOf("`", i + 1);
      if (j > i + 1) {
        flush();
        const c = document.createElement("code");
        c.className = "inline-code";
        c.textContent = line.slice(i + 1, j);
        parent.appendChild(c);
        i = j + 1;
        continue;
      }
    }
    buf += line[i];
    i++;
  }
  flush();
}

function renderTextBlock(parent, text) {
  text.split(NL).forEach((line) => {
    const div = document.createElement("div");
    div.className = "md-line";
    const m = line.trimStart();
    if (m.startsWith("### ") || m.startsWith("## ") || m.startsWith("# ")) {
      div.className = "md-line md-h";
      addInline(div, m.slice(m.indexOf(" ") + 1));
    } else if (m.startsWith("* ") || m.startsWith("- ")) {
      addInline(div, "• " + m.slice(2));
    } else {
      addInline(div, line);
    }
    parent.appendChild(div);
  });
}

function renderCodeBlock(parent, lang, code) {
  const box = document.createElement("div");
  box.className = "code-block";
  const head = document.createElement("div");
  head.className = "code-head";
  const label = document.createElement("span");
  label.className = "code-lang";
  label.textContent = lang || "kod";
  const btn = document.createElement("button");
  btn.className = "code-copy";
  btn.textContent = "📋 Kopyala";
  btn.onclick = () => copyText(code, btn);
  head.appendChild(label);
  head.appendChild(btn);
  const pre = document.createElement("pre");
  const codeEl = document.createElement("code");
  codeEl.textContent = code;
  pre.appendChild(codeEl);
  box.appendChild(head);
  box.appendChild(pre);
  parent.appendChild(box);
}

function renderRich(container, text) {
  const segments = text.split("```");
  // Kapanmamış son kod bloğu varsa düz metin say
  const closedCount = (segments.length % 2 === 1) ? segments.length : segments.length - 1;
  segments.forEach((seg, idx) => {
    if (idx % 2 === 0 || idx >= closedCount) {
      const t = (idx % 2 === 1) ? "```" + seg : seg;
      let tt = t;
      while (tt.startsWith(NL)) tt = tt.slice(1);
      while (tt.endsWith(NL)) tt = tt.slice(0, -1);
      if (tt.trim() !== "") renderTextBlock(container, tt);
      return;
    }
    let lang = "";
    let code = seg;
    const nl = seg.indexOf(NL);
    if (nl >= 0) {
      const first = seg.slice(0, nl).trim();
      if (first.length <= 20 && first.indexOf(" ") === -1) {
        lang = first;
        code = seg.slice(nl + 1);
      }
    }
    while (code.endsWith(NL)) code = code.slice(0, -1);
    renderCodeBlock(container, lang, code);
  });
}

function appendMessage(role, text, metaText = "") {
  const chat = document.getElementById("chat");
  const div = document.createElement("div");
  div.className = "msg " + role;
  if (role === "bot") { renderRich(div, text); } else { div.textContent = text; }
  if (metaText) {
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = metaText;
    div.appendChild(meta);
  }
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

async function sendMsg() {
  const input = document.getElementById("prompt");
  const text = input.value.trim();
  if (!text && !attachedFiles.length) return;

  const names = attachedFiles.map(f => f.name);
  const userLabel = names.length
    ? (text ? text + " [" + names.join(", ") + "]" : "[" + names.join(", ") + "]")
    : text;
  appendMessage("user", userLabel);

  const payload = {
    message: text,
    attachments: attachedFiles
  };

  input.value = "";
  clearAttachment();

  appendMessage("bot", "⏳ Analiz ediliyor...");
  const pending = document.getElementById("chat").lastChild;

  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    });
    const rawText = await res.text();
    let data;
    try {
      data = JSON.parse(rawText);
    } catch (_) {
      appendMessage("bot", "Sunucu JSON dışı yanıt döndürdü (HTTP " + res.status + ").");
      return;
    }

    if (!res.ok || data.error) {
      appendMessage("bot", "Hata: " + (data.error || ("HTTP " + res.status)));
    } else {
      appendMessage("bot", data.reply, "Model: " + data.model);
    }
  } catch (err) {
    appendMessage("bot", "Bağlantı hatası: " + err.message);
  } finally {
    if (pending && pending.parentNode) pending.parentNode.removeChild(pending);
  }
}

async function clearChat() {
  await fetch("/clear", { method: "POST" });
  document.getElementById("chat").innerHTML = "";
  refreshChatList();
}

// ---- Sohbet geçmişi ----
let currentChatId = null;

function toggleSidebar() {
  const sb = document.getElementById("sidebar");
  const ov = document.getElementById("sidebar-overlay");
  const open = sb.classList.toggle("open");
  ov.style.display = open ? "block" : "none";
  if (open) refreshChatList();
}

async function refreshChatList() {
  try {
    const res = await fetch("/chats");
    const data = await res.json();
    currentChatId = data.current;
    const list = document.getElementById("chat-list");
    list.innerHTML = "";
    if (!data.chats.length) {
      const n = document.createElement("div");
      n.className = "empty-note";
      n.textContent = "Henüz kayıtlı sohbet yok.";
      list.appendChild(n);
      return;
    }
    data.chats.forEach(c => {
      const row = document.createElement("div");
      row.className = "chat-row" + (c.id === currentChatId ? " active" : "");
      const t = document.createElement("button");
      t.className = "chat-title";
      t.textContent = c.title;
      t.onclick = () => openChat(c.id);
      const d = document.createElement("button");
      d.className = "chat-del";
      d.textContent = "🗑";
      d.title = "Sil";
      d.onclick = (e) => { e.stopPropagation(); deleteChat(c.id); };
      row.appendChild(t);
      row.appendChild(d);
      list.appendChild(row);
    });
  } catch (_) {}
}

function renderMessages(messages) {
  document.getElementById("chat").innerHTML = "";
  messages.forEach(m => appendMessage(m.role, m.text, m.meta || ""));
}

async function openChat(id) {
  try {
    const res = await fetch("/chats/" + encodeURIComponent(id));
    const data = await res.json();
    if (!res.ok || data.error) return;
    renderMessages(data.messages);
    currentChatId = id;
    if (document.getElementById("sidebar").classList.contains("open")) toggleSidebar();
  } catch (_) {}
}

async function newChat() {
  await fetch("/chats/new", { method: "POST" });
  document.getElementById("chat").innerHTML = "";
  currentChatId = null;
  if (document.getElementById("sidebar").classList.contains("open")) toggleSidebar();
}

async function deleteChat(id) {
  if (!confirm("Bu sohbet silinsin mi?")) return;
  const res = await fetch("/chats/" + encodeURIComponent(id), { method: "DELETE" });
  const data = await res.json();
  if (data.reset_current) {
    document.getElementById("chat").innerHTML = "";
    currentChatId = null;
  }
  refreshChatList();
}

// Sayfa açılınca mevcut sohbeti geri yükle
(async function restoreCurrent() {
  try {
   const res = await fetch("/chats");
    const data = await res.json();
    currentChatId = data.current;
    if (data.current) await openChat(data.current);
  } catch (_) {}
})();
</script>
</body>
</html>
"""

URL_PATTERN = re.compile(r"https?://[^\s<>'\"]+", re.IGNORECASE)

MAX_URLS = 5
MAX_PAGE_CHARS = 60_000
MAX_LINK_BYTES = 15 * 1024 * 1024
MAX_INLINE_BYTES = 19 * 1024 * 1024  # Gemini satır içi istek sınırı (~20 MB)

BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
}

LINK_SYSTEM_PROMPT = (
    "Kullanıcı bir veya daha fazla web bağlantısı paylaştı. Bağlantı içerikleri mesajın içinde "
    "'[Bağlantı İçeriği - ...]' blokları olarak verilmiştir; ayrıca URL context aracıyla sayfaları "
    "kendin de getirebilirsin. Görevin: sayfa içeriğini baştan sona, eksiksiz ve dikkatli analiz etmek "
    "ve kullanıcının sorusunu bu içeriğe dayanarak ayrıntılı, doğru ve düzenli şekilde yanıtlamak. "
    "Sayfada olmayan bilgiyi uydurma; bir bölüm okunamadıysa bunu açıkça belirt ve okunabilen kısımlar "
    "üzerinden en iyi analizi yap. Kullanıcı yalnızca bağlantı gönderdiyse sayfanın amacını, ana "
    "başlıklarını, önemli bilgi/veri/rakamlarını ve sonuçlarını kapsamlı biçimde özetle. "
    "Kullanıcının yazdığı dilde (varsayılan Türkçe) yanıt ver."
)

def _clean_url(u: str) -> str:
    while u and u[-1] in ".,;:!?]}":
        u = u[:-1]
    while u.endswith(")") and u.count(")") > u.count("("):
        u = u[:-1]
    return u

def extract_urls(text: str) -> list:
    urls = []
    for u in URL_PATTERN.findall(text or ""):
        u = _clean_url(u)
        if u and u not in urls:
            urls.append(u)
    return urls[:MAX_URLS]

def _is_public_host(hostname: str) -> bool:
    """Sunucunun iç ağına erişimi engeller (SSRF koruması)."""
    try:
        infos = socket.getaddrinfo(hostname, None)
    except Exception:
        return False
    for info in infos:
        try:
            ip = ipaddress.ip_address(info[4][0].split("%")[0])
        except ValueError:
            return False
        if (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
                or ip.is_reserved or ip.is_unspecified):
            return False
    return True

def safe_get(url: str) -> dict:
    deadline = time.time() + 25
    current = url
    for _ in range(6):
        p = urlparse(current)
        if p.scheme not in ("http", "https") or not p.hostname:
            raise ValueError("Geçersiz bağlantı")
        if not _is_public_host(p.hostname):
            raise ValueError("Bu adrese erişim izni yok veya adres çözümlenemedi")
        resp = requests.get(
            current, headers=BROWSER_HEADERS, timeout=(5, 12),
            stream=True, allow_redirects=False,
        )
        try:
            if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("Location"):
                current = urljoin(current, resp.headers["Location"])
                continue
            if resp.status_code >= 400:
                raise ValueError(f"Site HTTP {resp.status_code} döndürdü (robot erişimini engelliyor veya giriş istiyor olabilir)")
            chunks, size, truncated = [], 0, False
            for chunk in resp.iter_content(65536):
                if not chunk:
                    continue
                size += len(chunk)
                if size > MAX_LINK_BYTES or time.time() > deadline:
                    truncated = True
                    break
                chunks.append(chunk)
            ctype = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            return {"url": current, "ctype": ctype, "data": b"".join(chunks), "truncated": truncated}
        finally:
            resp.close()
    raise ValueError("Çok fazla yönlendirme")

def decode_bytes(data: bytes) -> str:
    for enc in ("utf-8", "cp1254"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("latin-1", errors="replace")

def html_to_text(raw: bytes, base_url: str):
    soup = BeautifulSoup(raw, "html.parser")
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    descs = []
    for m in soup.find_all("meta"):
        key = (m.get("name") or m.get("property") or "").lower()
        if key in ("description", "og:description", "og:title") and m.get("content"):
            c = m["content"].strip()
            if c and c not in descs:
                descs.append(c)
    links, seen = [], set()
    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"].strip())
        label = " ".join(a.get_text(" ").split())[:80]
        if href.startswith(("http://", "https://")) and label and href not in seen:
            seen.add(href)
            links.append(f"- {label}: {href}")
        if len(links) >= 40:
            break
    for tag in soup(["script", "style", "noscript", "svg", "template", "iframe"]):
        tag.decompose()
    root = soup.body or soup
    lines = [" ".join(line.split()) for line in root.get_text("\n").splitlines()]
    text = "\n".join(line for line in lines if line)
    return title, " | ".join(descs), text, links

def fetch_url_content(url: str) -> dict:
    """Bir bağlantıyı okur. Dönüş: {'url', 'text'} veya {'url', 'bytes', 'mime'} veya {'url', 'error'}."""
    try:
        info = safe_get(url)
    except Exception as e:
        return {"url": url, "error": str(e)}

    final_url, data, ctype = info["url"], info["data"], info["ctype"]

    if data[:4] == b"%PDF" or ctype == "application/pdf":
        if info["truncated"]:
            return {"url": final_url, "error": "PDF çok büyük (15 MB üstü) veya geç indi"}
        return {"url": final_url, "bytes": data, "mime": "application/pdf"}

    if ctype in ("image/jpeg", "image/png", "image/webp", "image/heic", "image/heif"):
        if info["truncated"]:
            return {"url": final_url, "error": "Görsel çok büyük"}
        return {"url": final_url, "bytes": data, "mime": ctype}

    head = data[:2048].lstrip().lower()
    is_html = ctype in ("text/html", "application/xhtml+xml") or head.startswith((b"<!doctype html", b"<html"))
    if is_html:
        title, desc, text, links = html_to_text(data, final_url)
        too_long = len(text) > MAX_PAGE_CHARS
        text = text[:MAX_PAGE_CHARS]
        block = f"[Bağlantı İçeriği - {final_url}]\nBaşlık: {title}\n"
        if desc:
            block += f"Açıklama: {desc}\n"
        block += f"İçerik:\n{text}"
        if too_long or info["truncated"]:
            block += "\n[...içerik uzun olduğu için kısaltıldı...]"
        if len(text) < 300:
            block += ("\n[Not: Sayfanın görünür metni çok kısa; içerik JavaScript ile yükleniyor olabilir. "
                      "URL context aracıyla sayfayı kendin getirmeyi dene.]")
        if links:
            block += "\n\nSayfadaki bağlantılar:\n" + "\n".join(links)
        return {"url": final_url, "text": block}

    if ctype.startswith("text/") or ctype in (
        "application/json", "application/xml", "application/rss+xml", "application/atom+xml"
    ):
        text = decode_bytes(data)
        too_long = len(text) > MAX_PAGE_CHARS
        block = f"[Bağlantı İçeriği - {final_url}]\n{text[:MAX_PAGE_CHARS]}"
        if too_long or info["truncated"]:
            block += "\n[...içerik uzun olduğu için kısaltıldı...]"
        return {"url": final_url, "text": block}

    return {"url": final_url, "error": f"Desteklenmeyen içerik türü ({ctype or 'bilinmiyor'})"}

def build_url_tools():
    try:
        return [types.Tool(url_context=types.UrlContext())]
    except Exception:
        return None

def estimate_tokens(contents_list) -> int:
    total_chars = 0
    for item in contents_list:
        for p in getattr(item, "parts", []) or []:
            if getattr(p, "text", None):
                total_chars += len(p.text)
            elif getattr(p, "inline_data", None) and getattr(p.inline_data, "data", None):
                total_chars += len(p.inline_data.data) // 2
    return max(1, total_chars // 3)

def trim_history_to_budget(max_tokens: int = MAX_HISTORY_TOKENS):
    while len(HISTORY) > 2 and estimate_tokens(HISTORY) > max_tokens:
        del HISTORY[:2]

def _load_chats() -> dict:
    try:
        with open(CHATS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}
    except Exception:
        return {}

def _write_chats(chats: dict):
    tmp = CHATS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(chats, f, ensure_ascii=False)
    os.replace(tmp, CHATS_FILE)

def save_exchange(user_label: str, ctx_text: str, reply: str, model_name: str):
    """Kullanıcı mesajı + yapay zeka yanıtını aktif sohbete kaydeder."""
    global CURRENT_CHAT_ID
    try:
        with CHATS_LOCK:
            chats = _load_chats()
            chat = chats.get(CURRENT_CHAT_ID) if CURRENT_CHAT_ID else None
            if not chat:
                CURRENT_CHAT_ID = uuid.uuid4().hex[:12]
                title = (user_label or "Yeni sohbet").strip().replace("\n", " ")
                chat = {
                    "id": CURRENT_CHAT_ID,
                    "title": title[:40] or "Yeni sohbet",
                    "created": time.time(),
                    "messages": [],
                }
                chats[CURRENT_CHAT_ID] = chat
            chat["messages"].append({"role": "user", "text": user_label, "ctx": (ctx_text or "")[:100000]})
            chat["messages"].append({"role": "bot", "text": reply, "meta": "Model: " + model_name})
            chat["updated"] = time.time()
            _write_chats(chats)
    except Exception as e:
        print("Sohbet kaydedilemedi:", e)

def rebuild_history_from_chat(chat: dict):
    """Kaydedilmiş sohbetten modelin bağlamını (HISTORY) yeniden kurar."""
    HISTORY.clear()
    msgs = chat.get("messages", [])
    i = 0
    while i + 1 < len(msgs):
        u, b = msgs[i], msgs[i + 1]
        if u.get("role") == "user" and b.get("role") == "bot":
            user_text = u.get("ctx") or u.get("text") or "."
            HISTORY.append(types.Content(role="user", parts=[types.Part.from_text(text=user_text)]))
            HISTORY.append(types.Content(role="model", parts=[types.Part.from_text(text=b.get("text") or ".")]))
        i += 2
    trim_history_to_budget(MAX_HISTORY_TOKENS)

@app.route("/chats", methods=["GET"])
def list_chats():
    with CHATS_LOCK:
        chats = _load_chats()
    items = sorted(chats.values(), key=lambda c: c.get("updated", 0), reverse=True)
    return jsonify({
        "current": CURRENT_CHAT_ID if CURRENT_CHAT_ID in chats else None,
        "chats": [{"id": c["id"], "title": c.get("title", "Sohbet")} for c in items],
    })

@app.route("/chats/new", methods=["POST"])
def new_chat():
    global CURRENT_CHAT_ID
    CURRENT_CHAT_ID = None
    HISTORY.clear()
    return jsonify({"ok": True})

@app.route("/chats/<chat_id>", methods=["GET"])
def get_chat(chat_id):
    global CURRENT_CHAT_ID
    with CHATS_LOCK:
        chat = _load_chats().get(chat_id)
    if not chat:
        return jsonify({"error": "Sohbet bulunamadı."}), 404
    CURRENT_CHAT_ID = chat_id
    rebuild_history_from_chat(chat)
    return jsonify({
        "id": chat_id,
        "title": chat.get("title", ""),
        "messages": [
            {"role": m.get("role"), "text": m.get("text", ""), "meta": m.get("meta", "")}
            for m in chat.get("messages", [])
        ],
    })

@app.route("/chats/<chat_id>", methods=["DELETE"])
def delete_chat(chat_id):
    global CURRENT_CHAT_ID
    with CHATS_LOCK:
        chats = _load_chats()
        chats.pop(chat_id, None)
        _write_chats(chats)
    reset = (chat_id == CURRENT_CHAT_ID)
    if reset:
        CURRENT_CHAT_ID = None
        HISTORY.clear()
    return jsonify({"ok": True, "reset_current": reset})

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/clear", methods=["POST"])
def clear():
    global CURRENT_CHAT_ID
    CURRENT_CHAT_ID = None
    HISTORY.clear()
    return jsonify({"ok": True})

@app.route("/chat", methods=["POST"])
def chat():
    try:
        if not client:
            return jsonify({"error": "GEMINI_API_KEY tanımlı değil."}), 500

        body = request.get_json(silent=True) or {}
        user_msg = (body.get("message") or "").strip()

        attachments = body.get("attachments")
        if not isinstance(attachments, list):
            attachments = []
        legacy = body.get("attachment")  # eski tek dosya biçimi
        if isinstance(legacy, dict):
            attachments.append(legacy)
        attachments = [a for a in attachments if isinstance(a, dict)]

        found_urls = extract_urls(user_msg)
        has_url = len(found_urls) > 0
        model_candidates = PRO_MODELS if has_url else STANDARD_MODELS

        enriched_text = user_msg
        parts = []
        history_user_parts = []
        inline_bytes = 0
        att_names = []

        # ---- Ekli dosyalar (çoklu) ----
        for att in attachments:
            kind = att.get("kind")
            name = att.get("name") or "dosya"
            att_names.append(name)
            if kind in ("image", "pdf") and att.get("data"):
                try:
                    raw_bytes = base64.b64decode(att["data"])
                except Exception as e:
                    return jsonify({"error": f"Dosya işlenemedi ({name}): {str(e)}"}), 400
                inline_bytes += len(raw_bytes)
                if inline_bytes > MAX_INLINE_BYTES:
                    return jsonify({"error": "Dosyaların toplam boyutu çok büyük (en fazla ~19 MB). Birkaç parça halinde gönderin."}), 400
                mime = "application/pdf" if kind == "pdf" else (att.get("mime_type") or "image/jpeg")
                label_part = types.Part.from_text(text=f"[Ekli dosya: {name}]")
                file_part = types.Part.from_bytes(data=raw_bytes, mime_type=mime)
                parts.extend([label_part, file_part])
                history_user_parts.extend([label_part, file_part])
            elif kind == "text" and att.get("text"):
                enriched_text += f"\n\n[Dosya İçeriği - {name}]:\n{att['text']}"

        # ---- Bağlantılar ----
        if has_url:
            with ThreadPoolExecutor(max_workers=len(found_urls)) as pool:
                results = list(pool.map(fetch_url_content, found_urls))
            for r in results:
                if r.get("error"):
                    enriched_text += (
                        f"\n\n[Bağlantı Okunamadı - {r['url']}: {r['error']}]"
                        "\n[Not: URL context aracıyla bu sayfayı kendin getirmeyi dene.]"
                    )
                elif r.get("bytes"):
                    if inline_bytes + len(r["bytes"]) <= MAX_INLINE_BYTES:
                        inline_bytes += len(r["bytes"])
                        label_part = types.Part.from_text(text=f"[Bağlantıdan alınan dosya: {r['url']}]")
                        file_part = types.Part.from_bytes(data=r["bytes"], mime_type=r["mime"])
                        parts.extend([label_part, file_part])
                        history_user_parts.extend([label_part, file_part])
                    else:
                        enriched_text += f"\n\n[Bağlantıdaki dosya boyut sınırı nedeniyle eklenemedi - {r['url']}]"
                else:
                    enriched_text += "\n\n" + r["text"]

        if not enriched_text and attachments:
            enriched_text = "Ekli dosyaları oku ve içeriklerini ayrıntılı şekilde analiz edip özetle."

        if enriched_text:
            parts.append(types.Part.from_text(text=enriched_text))
            history_user_parts.append(types.Part.from_text(text=enriched_text))

        if not parts:
            return jsonify({"error": "Boş mesaj gönderilemez."}), 400

        trim_history_to_budget(MAX_HISTORY_TOKENS)
        contents = list(HISTORY)
        contents.append(types.Content(role="user", parts=parts))

        # ---- Yapılandırma denemeleri (bağlantı varsa: araçlı -> araçsız) ----
        attempts = [None]
        if has_url:
            attempts = []
            tools = build_url_tools()
            try:
                if tools:
                    attempts.append(types.GenerateContentConfig(system_instruction=LINK_SYSTEM_PROMPT, tools=tools))
                attempts.append(types.GenerateContentConfig(system_instruction=LINK_SYSTEM_PROMPT))
            except Exception:
                attempts = [None]

        last_error = None
        for model_name in model_candidates:
            for idx, cfg in enumerate(attempts):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=cfg,
                    )
                    if not response.text and idx < len(attempts) - 1:
                        continue
                    reply_text = response.text or "Yanıt üretilemedi."
                    HISTORY.append(types.Content(role="user", parts=history_user_parts))
                    HISTORY.append(types.Content(role="model", parts=[types.Part.from_text(text=reply_text)]))
                    trim_history_to_budget(MAX_HISTORY_TOKENS)
                    if att_names:
                        joined = ", ".join(att_names)
                        user_label = (user_msg + " [" + joined + "]") if user_msg else "[" + joined + "]"
                    else:
                        user_label = user_msg
                    save_exchange(user_label, enriched_text or "[Görsel/dosya gönderildi]", reply_text, model_name)
                    return jsonify({"reply": reply_text, "model": model_name})
                except Exception as e:
                    last_error = str(e)
                    continue

        return jsonify({"error": f"Tüm modeller başarısız oldu: {last_error}"}), 500
    except Exception as e:
        return jsonify({"error": f"Sunucu hatası: {str(e)}"}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port) 
