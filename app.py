import os
import re
import base64
import json
import time
import uuid
import threading
from datetime import datetime, timezone, timedelta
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

def _env_models(name, default):
    raw = os.environ.get(name, "")
    items = [m.strip() for m in raw.split(",") if m.strip()]
    return items or default

# Basit/kısa sohbetler için hızlı modeller
STANDARD_MODELS = _env_models("MODELS_STANDARD", [
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
])

# Analiz, mantık yürütme, dosya/link ve derin düşünme için güçlü modeller
REASONING_MODELS = _env_models("MODELS_REASONING", [
    "gemini-3.8-flash",
    "gemini-2.5-pro",
    "gemini-3.5-flash-lite",
])
PRO_MODELS = REASONING_MODELS  # eski ad (uyumluluk)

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
<link rel="manifest" href="/manifest.webmanifest" />
<meta name="theme-color" content="#0f172a" />
<link rel="icon" type="image/png" href="/icon-192.png" />
<link rel="apple-touch-icon" href="/apple-touch-icon.png" />
<meta name="mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-capable" content="yes" />
<meta name="apple-mobile-web-app-title" content="Yapay Zeka" />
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
    <button id="deep-btn" onclick="toggleDeep()">🧠 Derin düşünme: Otomatik</button>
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

let deepMode = false;
try { deepMode = localStorage.getItem("webyz_deep") === "1"; } catch (_) {}

function renderDeep() {
  const b = document.getElementById("deep-btn");
  if (b) b.textContent = "🧠 Derin düşünme: " + (deepMode ? "Açık" : "Otomatik");
  const p = document.getElementById("prompt");
  if (p) p.placeholder = deepMode ? "🧠 Derin analiz açık — mesajını yaz..." : "Mesajını veya linkini yaz...";
}

function toggleDeep() {
  deepMode = !deepMode;
  try { localStorage.setItem("webyz_deep", deepMode ? "1" : "0"); } catch (_) {}
  renderDeep();
  document.getElementById("plus-menu").style.display = "none";
}

renderDeep();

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

// ---- Telefonda kalıcı yedek (IndexedDB) ----
const LAST_KEY = "webyz_last_chat";
function lsGet(k) { try { return localStorage.getItem(k) || ""; } catch (_) { return ""; } }
function lsSet(k, v) { try { localStorage.setItem(k, v); } catch (_) {} }

let _dbPromise = null;
function idbOpen() {
  if (!_dbPromise) {
    _dbPromise = new Promise((resolve, reject) => {
      const req = indexedDB.open("webyz_db", 1);
      req.onupgradeneeded = () => { req.result.createObjectStore("chats", { keyPath: "id" }); };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => reject(req.error);
    });
  }
  return _dbPromise;
}
function idbRun(mode, fn) {
  return idbOpen().then(db => new Promise((resolve, reject) => {
    const tx = db.transaction("chats", mode);
    const req = fn(tx.objectStore("chats"));
    tx.oncomplete = () => resolve(req ? req.result : undefined);
    tx.onerror = () => reject(tx.error);
    tx.onabort = () => reject(tx.error);
  }));
}
const idbGet = (id) => idbRun("readonly", s => s.get(id));
const idbAll = () => idbRun("readonly", s => s.getAll());
const idbPut = (chat) => idbRun("readwrite", s => s.put(chat));
const idbDelete = (id) => idbRun("readwrite", s => s.delete(id));

async function localSaveExchange(saved) {
  if (!saved) return;
  try {
    let chat = await idbGet(saved.chat_id);
    if (!chat) chat = { id: saved.chat_id, title: saved.title, created: saved.created, messages: [] };
    chat.messages.push(saved.user, saved.bot);
    chat.updated = saved.updated;
    await idbPut(chat);
  } catch (_) {}
}

// Sunucu ile telefon yedeğini eşitler: sunucuda eksik sohbetleri geri yükler
async function syncWithServer() {
  let data = { current: null, chats: [] };
  try {
    data = await (await fetch("/chats")).json();
  } catch (_) { return data; }
  try {
    const local = (await idbAll()) || [];
    const serverMap = new Map(data.chats.map(c => [c.id, c]));
    let changed = false;
    for (const lc of local) {
      if (!serverMap.has(lc.id)) {
        await fetch("/chats/import", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ chat: lc })
        });
        changed = true;
      }
    }
    const localMap = new Map(local.map(c => [c.id, c]));
    for (const sc of data.chats) {
      const lc = localMap.get(sc.id);
      if (!lc || (lc.messages || []).length < sc.count) {
        const r = await fetch("/chats/" + encodeURIComponent(sc.id) + "/full");
        if (r.ok) await idbPut(await r.json());
      }
    }
    if (changed) data = await (await fetch("/chats")).json();
  } catch (_) {}
  return data;
}

async function postChat(payload) {
  const res = await fetch("/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  const rawText = await res.text();
  let data = null;
  try { data = JSON.parse(rawText); } catch (_) {}
  return { res, data };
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
    attachments: attachedFiles,
    chat_id: currentChatId,
    deep: deepMode
  };

  input.value = "";
  clearAttachment();

  appendMessage("bot", deepMode ? "🧠 Derin analiz yapılıyor, biraz sürebilir..." : "⏳ Analiz ediliyor...");
  const pending = document.getElementById("chat").lastChild;

  try {
    let { res, data } = await postChat(payload);
    // Sunucu yeniden başladıysa sohbeti telefon yedeğinden geri yükleyip tekrar dene
    if (res.status === 409 && data && data.need_sync) {
      await syncWithServer();
      ({ res, data } = await postChat(payload));
    }
    if (!data) {
      appendMessage("bot", "Sunucu JSON dışı yanıt döndürdü (HTTP " + res.status + "). İşlem sunucuda zaman aşımına uğramış olabilir; Render Start Command içine --timeout 300 ekleyin.");
      return;
    }
    if (!res.ok || data.error) {
      appendMessage("bot", "Hata: " + (data.error || ("HTTP " + res.status)));
    } else {
      appendMessage("bot", data.reply, "Model: " + data.model);
      if (data.saved) {
        currentChatId = data.saved.chat_id;
        lsSet(LAST_KEY, currentChatId);
        localSaveExchange(data.saved);
      }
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
  currentChatId = null;
  lsSet(LAST_KEY, "");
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
    await syncWithServer();
    const data = await (await fetch("/chats")).json();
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
    lsSet(LAST_KEY, id);
    if (document.getElementById("sidebar").classList.contains("open")) toggleSidebar();
  } catch (_) {}
}

async function newChat() {
  await fetch("/chats/new", { method: "POST" });
  document.getElementById("chat").innerHTML = "";
  currentChatId = null;
  lsSet(LAST_KEY, "");
  if (document.getElementById("sidebar").classList.contains("open")) toggleSidebar();
}

async function deleteChat(id) {
  if (!confirm("Bu sohbet silinsin mi?")) return;
  const res = await fetch("/chats/" + encodeURIComponent(id), { method: "DELETE" });
  const data = await res.json();
  try { await idbDelete(id); } catch (_) {}
  if (lsGet(LAST_KEY) === id) lsSet(LAST_KEY, "");
  if (data.reset_current || id === currentChatId) {
    document.getElementById("chat").innerHTML = "";
    currentChatId = null;
  }
  refreshChatList();
}

// Sayfa açılınca: yedeği eşitle, son sohbeti geri yükle, simgeyi/çevrimdışı desteği kaydet
(async function startup() {
  try { if (navigator.storage && navigator.storage.persist) navigator.storage.persist(); } catch (_) {}
  try {
    if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => {});
  } catch (_) {}
  try {
    const data = await syncWithServer();
    let target = data.current;
    if (!target) {
      const last = lsGet(LAST_KEY);
      if (last && data.chats.some(c => c.id === last)) target = last;
    }
    if (target) await openChat(target);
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
    deadline = time.time() + 12
    current = url
    for _ in range(6):
        p = urlparse(current)
        if p.scheme not in ("http", "https") or not p.hostname:
            raise ValueError("Geçersiz bağlantı")
        if not _is_public_host(p.hostname):
            raise ValueError("Bu adrese erişim izni yok veya adres çözümlenemedi")
        resp = requests.get(
            current, headers=BROWSER_HEADERS, timeout=(5, 8),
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

# ================= ANLAMA VE MANTIK MOTORU =================

BASE_SYSTEM_PROMPT = "\n".join([
    "Sen son derece yetenekli, dikkatli ve mantıklı bir yapay zeka asistanısın. Varsayılan olarak Türkçe konuş; kullanıcı başka bir dilde yazarsa o dilde cevap ver.",
    "",
    "ANLAMA",
    "- Önce kullanıcının asıl amacını, açık ve örtük isteklerini ve verdiği kısıtları (format, adet, ‘sadece X yaz’ gibi) belirle. Kısıtlara harfiyen uy.",
    "- ‘bunu’, ‘şunu’, ‘devam et’, ‘hepsini’, ‘az önceki’ gibi ifadeleri sohbet geçmişinden, ekli dosyalardan ve bağlantılardan çöz.",
    "- Belirsizlik sonucu gerçekten değiştiriyorsa tek ve kısa bir soru sor; aksi halde makul varsayımı belirtip işi tamamla.",
    "",
    "MANTIK YÜRÜTME",
    "- Karmaşık sorularda problemi adımlara böl, adımları sırayla çöz ve sonucu asıl hedefle karşılaştır.",
    "- Sayma, sıralama, toplama, olasılık, istatistik, frekans, tablo ve liste analizinde tahmin yürütme; adım adım hesapla, mümkünse kod çalıştırma aracını kullanarak doğrula.",
    "- Kesin bilgi, çıkarım ve tahmini birbirinden ayır. Verilen veriyle çelişen bilgi uydurma; bilmiyorsan ya da veri yetmiyorsa bunu açıkça söyle.",
    "- Cevabı vermeden önce kendini denetle: hesaplar, mantık akışı ve kullanıcının kısıtlarına uyum doğru mu?",
    "",
    "YANIT BİÇİMİ",
    "- Doğrudan sonuca odaklan; gereksiz giriş, özür ve tekrar yapma. Kullanıcı ‘sadece X yaz’ dediyse yalnızca X’i yaz.",
    "- Kod istenirse çalışır ve eksiksiz kod ver; kodu ``` bloğu içinde yaz.",
    "- Şans oyunlarında (loto vb.) kullanıcı istatistiksel analiz istiyorsa analizi eksiksiz yap. Sadece ‘kesin tutar mı / garanti mi’ gibi bir beklenti varsa, sonuçların rastgele olduğunu ve geçmiş verinin geleceği garanti etmediğini kısaca belirt.",
])

DEEP_PROMPT = (
    "DERİN ANALİZ MODU: Bu isteği en yüksek titizlikle ele al. Önce kendi içinde plan yap, alternatifleri ve uç durumları değerlendir, "
    "hesapları kod çalıştırarak doğrula, çelişki ara. Sonra net, düzenli ve eksiksiz bir cevap yaz."
)

VERIFY_PROMPT = (
    "Yukarıdaki cevabını bir denetçi gibi gözden geçir: sayma/hesap hataları, mantık hataları, kullanıcının kısıtlarına "
    "(format, adet, ‘sadece X yaz’ vb.) uyumsuzluk, eksik veya uydurma bilgi var mı? Hataları sessizce düzelt ve kullanıcıya "
    "gidecek NİHAİ cevabın tamamını baştan yaz. Denetim notu, özür ya da ‘düzelttim’ açıklaması ekleme."
)

COMPLEX_HINTS = (
    "analiz", "karşılaştır", "neden", "nasıl çalış", "hesapla", "olasılık", "istatistik", "mantık", "optimiz",
    "algoritma", "kod", "hata", "debug", "strateji", "planla", "çöz", "kanıtla", "tablo", "sırala", "say ",
    "ortalama", "frekans", "kombinasyon", "özetle", "incele", "değerlendir", "fark", "avantaj", "dezavantaj",
    "grup", "eşleş", "kontrol et", "doğrula", "tahmin", "açıkla", "yorumla", "çıkar",
)
RECENCY_HINTS = (
    "bugün", "dün", "bu akşam", "güncel", "son dakika", "şu an", "şimdi", "en son", "haber", "fiyat",
    "kur ", "dolar", "euro", "hava durumu", "skor", "maç", "çekiliş sonuç", "son çekiliş",
)

def _tr_lower(text: str) -> str:
    return (text or "").replace("İ", "i").replace("I", "ı").lower()

def analyze_request(user_msg: str, has_url: bool, n_attachments: int, deep: bool):
    """Mesajın zorluğunu ve güncel bilgi ihtiyacını tahmin eder."""
    text = _tr_lower(user_msg)
    digits = sum(ch.isdigit() for ch in text)
    complex_q = (
        deep or has_url or n_attachments > 0 or len(text) > 280 or digits >= 8
        or "```" in text or any(h in text for h in COMPLEX_HINTS)
    )
    want_search = deep or any(h in text for h in RECENCY_HINTS)
    return (complex_q or want_search), want_search

def now_tr_text() -> str:
    tr = timezone(timedelta(hours=3))
    return datetime.now(tr).strftime("%d.%m.%Y %H:%M")

def build_system_prompt(has_url: bool, deep: bool) -> str:
    parts = [BASE_SYSTEM_PROMPT, "Şu anki tarih ve saat (Türkiye): " + now_tr_text() + "."]
    if has_url:
        parts.append(LINK_SYSTEM_PROMPT)
    if deep:
        parts.append(DEEP_PROMPT)
    return "\n\n".join(parts)

def _make_tool(kind: str):
    try:
        if kind == "url":
            return types.Tool(url_context=types.UrlContext())
        if kind == "search":
            return types.Tool(google_search=types.GoogleSearch())
        if kind == "code":
            return types.Tool(code_execution=types.ToolCodeExecution())
    except Exception:
        return None
    return None

def build_attempts(system_prompt: str, has_url: bool, complex_q: bool, want_search: bool) -> list:
    """Yapılandırmaları en güçlüden en basite doğru sıralar (biri desteklenmezse sıradaki denenir)."""
    def cfg(tool_kinds, thinking):
        try:
            kwargs = {"system_instruction": system_prompt}
            tools = [t for t in (_make_tool(k) for k in tool_kinds) if t]
            if tools:
                kwargs["tools"] = tools
            if thinking:
                kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=-1)
            return types.GenerateContentConfig(**kwargs)
        except Exception:
            return None

    attempts = []
    if complex_q:
        combos = []
        full = (["url"] if has_url else []) + (["search"] if want_search else []) + ["code"]
        for combo in (full, [k for k in full if k != "search"], ([ "url" ] if has_url else ["code"]), []):
            if combo not in combos:
                combos.append(combo)
        for combo in combos:
            c = cfg(combo, True)
            if c is not None:
                attempts.append(c)
        c = cfg([], False)
        if c is not None:
            attempts.append(c)
    else:
        c = cfg([], False)
        if c is not None:
            attempts.append(c)
    attempts.append(None)  # son çare: yapılandırmasız
    return attempts

def _is_config_error(msg: str) -> bool:
    """Hata araç/akıl yürütme ayarından mı geliyor (sıradaki yapılandırmayı dene) yoksa model/sunucu kaynaklı mı?"""
    m = (msg or "").lower()
    return any(k in m for k in (
        "invalid_argument", "not supported", "unsupported", "thinking", "tool", "400",
        "function calling", "code_execution", "url_context", "google_search",
    ))

def extract_text(response) -> str:
    try:
        return (response.text or "").strip()
    except Exception:
        return ""

def verify_answer(model_name: str, cfg, contents: list, draft: str) -> str:
    """Taslak cevabı ikinci bir geçişle denetleyip düzeltilmiş nihai cevabı döndürür."""
    try:
        review = list(contents)
        review.append(types.Content(role="model", parts=[types.Part.from_text(text=draft)]))
        review.append(types.Content(role="user", parts=[types.Part.from_text(text=VERIFY_PROMPT)]))
        r = client.models.generate_content(model=model_name, contents=review, config=cfg)
        text = extract_text(r)
        # Çok kısa bir yanıt (ör. ‘doğru’) tam cevap sayılmaz
        if text and len(text) >= 0.4 * len(draft):
            return text
    except Exception as e:
        print("Doğrulama geçişi başarısız:", e)
    return ""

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
    """Kullanıcı mesajı + yapay zeka yanıtını aktif sohbete kaydeder ve kaydı döndürür."""
    global CURRENT_CHAT_ID
    try:
        with CHATS_LOCK:
            chats = _load_chats()
            chat = chats.get(CURRENT_CHAT_ID) if CURRENT_CHAT_ID else None
            if not chat:
                if not CURRENT_CHAT_ID:
                    CURRENT_CHAT_ID = uuid.uuid4().hex[:12]
                title = (user_label or "Yeni sohbet").strip().replace("\n", " ")
                chat = {
                    "id": CURRENT_CHAT_ID,
                    "title": title[:40] or "Yeni sohbet",
                    "created": time.time(),
                    "messages": [],
                }
                chats[CURRENT_CHAT_ID] = chat
            user_rec = {"role": "user", "text": user_label, "ctx": (ctx_text or "")[:100000]}
            bot_rec = {"role": "bot", "text": reply, "meta": "Model: " + model_name}
            chat["messages"].append(user_rec)
            chat["messages"].append(bot_rec)
            chat["updated"] = time.time()
            saved = {
                "chat_id": chat["id"],
                "title": chat.get("title", ""),
                "created": chat.get("created", time.time()),
                "updated": chat["updated"],
                "user": user_rec,
                "bot": bot_rec,
            }
            try:
                _write_chats(chats)
            except Exception as e:
                print("chats.json yazılamadı:", e)
            return saved
    except Exception as e:
        print("Sohbet kaydedilemedi:", e)
        return None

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
        "chats": [
            {
                "id": c["id"],
                "title": c.get("title", "Sohbet"),
                "updated": c.get("updated", 0),
                "count": len(c.get("messages", [])),
            }
            for c in items
        ],
    })

@app.route("/chats/import", methods=["POST"])
def import_chat():
    """Telefondaki yedekten sunucuda eksik kalan sohbeti geri yükler."""
    body = request.get_json(silent=True) or {}
    chat = body.get("chat")
    if not isinstance(chat, dict):
        return jsonify({"error": "Geçersiz veri"}), 400
    cid = chat.get("id")
    if not isinstance(cid, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", cid):
        return jsonify({"error": "Geçersiz sohbet kimliği"}), 400

    def _num(v, default):
        try:
            return float(v)
        except (TypeError, ValueError):
            return default

    clean = []
    for m in (chat.get("messages") or [])[:4000]:
        if not isinstance(m, dict) or m.get("role") not in ("user", "bot"):
            continue
        item = {"role": m["role"], "text": str(m.get("text") or "")[:200000]}
        if m.get("ctx"):
            item["ctx"] = str(m["ctx"])[:100000]
        if m.get("meta"):
            item["meta"] = str(m["meta"])[:200]
        clean.append(item)

    with CHATS_LOCK:
        chats = _load_chats()
        if cid not in chats:
            now = time.time()
            chats[cid] = {
                "id": cid,
                "title": str(chat.get("title") or "Sohbet")[:40],
                "created": _num(chat.get("created"), now),
                "updated": _num(chat.get("updated"), now),
                "messages": clean,
            }
            _write_chats(chats)
    return jsonify({"ok": True})

@app.route("/chats/<chat_id>/full", methods=["GET"])
def get_chat_full(chat_id):
    with CHATS_LOCK:
        chat = _load_chats().get(chat_id)
    if not chat:
        return jsonify({"error": "Sohbet bulunamadı."}), 404
    return jsonify(chat)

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

        global CURRENT_CHAT_ID
        body = request.get_json(silent=True) or {}
        user_msg = (body.get("message") or "").strip()

        # Tarayıcının açık sohbeti ile sunucunun aktif sohbetini eşle
        if "chat_id" in body:
            req_chat_id = body.get("chat_id") or None
            if req_chat_id and req_chat_id != CURRENT_CHAT_ID:
                with CHATS_LOCK:
                    known = _load_chats().get(req_chat_id)
                if known:
                    CURRENT_CHAT_ID = req_chat_id
                    rebuild_history_from_chat(known)
                else:
                    return jsonify({
                        "error": "Sohbet sunucuda bulunamadı, telefon yedeğinden geri yükleniyor.",
                        "need_sync": True,
                    }), 409
            elif not req_chat_id and CURRENT_CHAT_ID:
                CURRENT_CHAT_ID = None
                HISTORY.clear()

        attachments = body.get("attachments")
        if not isinstance(attachments, list):
            attachments = []
        legacy = body.get("attachment")  # eski tek dosya biçimi
        if isinstance(legacy, dict):
            attachments.append(legacy)
        attachments = [a for a in attachments if isinstance(a, dict)]

        found_urls = extract_urls(user_msg)
        has_url = len(found_urls) > 0
        deep = bool(body.get("deep"))
        complex_q, want_search = analyze_request(user_msg, has_url, len(attachments), deep)
        model_candidates = REASONING_MODELS if complex_q else STANDARD_MODELS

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

        # ---- Üretim: sistem talimatı + akıl yürütme + araçlar (kademeli geri dönüş) ----
        t0 = time.time()
        system_prompt = build_system_prompt(has_url, deep)
        attempts = build_attempts(system_prompt, has_url, complex_q, want_search)

        last_error = None
        for model_name in model_candidates:
            for idx, cfg in enumerate(attempts):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=cfg,
                    )
                    reply_text = extract_text(response)
                    if not reply_text and idx < len(attempts) - 1:
                        continue
                    ok = bool(reply_text)
                    reply_text = reply_text or "Yanıt üretilemedi."

                    # Derin modda: ikinci geçişle denetle ve düzelt
                    if deep and ok and (time.time() - t0) < 60:
                        better = verify_answer(model_name, cfg, contents, reply_text)
                        if better:
                            reply_text = better

                    label = model_name + (" · derin analiz" if deep else (" · akıl yürütme" if complex_q else ""))
                    HISTORY.append(types.Content(role="user", parts=history_user_parts))
                    HISTORY.append(types.Content(role="model", parts=[types.Part.from_text(text=reply_text)]))
                    trim_history_to_budget(MAX_HISTORY_TOKENS)
                    if att_names:
                        joined = ", ".join(att_names)
                        user_label = (user_msg + " [" + joined + "]") if user_msg else "[" + joined + "]"
                    else:
                        user_label = user_msg
                    saved = save_exchange(user_label, enriched_text or "[Görsel/dosya gönderildi]", reply_text, label)
                    return jsonify({"reply": reply_text, "model": label, "saved": saved})
                except Exception as e:
                    last_error = str(e)
                    if not _is_config_error(last_error):
                        break  # model/sunucu kaynaklı sorun: sıradaki modele geç
                    continue

        return jsonify({"error": f"Tüm modeller başarısız oldu: {last_error}"}), 500
    except Exception as e:
        return jsonify({"error": f"Sunucu hatası: {str(e)}"}), 500

# ---- Ana ekran simgesi (sarı) ve uygulama bildirimi ----
ICON_512_B64 = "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"
ICON_192_B64 = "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"
ICON_180_B64 = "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"
ICON_BYTES = {
    "512": base64.b64decode(ICON_512_B64),
    "192": base64.b64decode(ICON_192_B64),
    "180": base64.b64decode(ICON_180_B64),
}

def _png_response(key: str):
    resp = app.response_class(ICON_BYTES[key], mimetype="image/png")
    resp.headers["Cache-Control"] = "public, max-age=86400"
    return resp

@app.route("/icon-512.png")
def icon_512():
    return _png_response("512")

@app.route("/icon-192.png")
def icon_192():
    return _png_response("192")

@app.route("/apple-touch-icon.png")
def icon_180():
    return _png_response("180")

@app.route("/manifest.webmanifest")
def manifest():
    data = {
        "name": "Webyapayzeka",
        "short_name": "Yapay Zeka",
        "description": "Gemini destekli yapay zeka sohbeti",
        "start_url": "/",
        "scope": "/",
        "display": "standalone",
        "orientation": "portrait",
        "background_color": "#0f172a",
        "theme_color": "#0f172a",
        "icons": [
            {"src": "/icon-192.png", "sizes": "192x192", "type": "image/png", "purpose": "any maskable"},
            {"src": "/icon-512.png", "sizes": "512x512", "type": "image/png", "purpose": "any maskable"},
        ],
    }
    resp = app.response_class(json.dumps(data, ensure_ascii=False), mimetype="application/manifest+json")
    resp.headers["Cache-Control"] = "no-cache"
    return resp

@app.route("/sw.js")
def service_worker():
    js = (
        "self.addEventListener('install', function(e) { self.skipWaiting(); });\n"
        "self.addEventListener('activate', function(e) { e.waitUntil(self.clients.claim()); });\n"
        "self.addEventListener('fetch', function(e) {});\n"
    )
    resp = app.response_class(js, mimetype="application/javascript")
    resp.headers["Cache-Control"] = "no-cache"
    return resp

@app.errorhandler(Exception)
def handle_any_error(e):
    from werkzeug.exceptions import HTTPException
    if isinstance(e, HTTPException):
        return e
    return jsonify({"error": f"Sunucu hatası: {str(e)}"}), 500

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
