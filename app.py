import os
import re
import base64
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
from flask import Flask, request, jsonify, render_template_string
from google import genai
from google.genai import types

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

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

MAX_HISTORY_TOKENS = 850_000

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Webyapayzeka</title>
<style>
  * { box-sizing: border-box; font-family: Arial, sans-serif; }
  html, body {
    margin: 0; padding: 0; background: #0f172a; color: #f8fafc;
    height: 100dvh; width: 100%; overflow: hidden;
  }
  .app-shell {
    display: flex; flex-direction: column; height: 100dvh; width: 100%;
  }
  header {
    flex-shrink: 0;
    padding: 12px 14px; background: #1e293b; border-bottom: 1px solid #334155;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }
  .header-left { display: flex; align-items: center; gap: 10px; min-width: 0; flex: 1; }
  header h1 {
    margin: 0; font-size: 16px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
  }
  #drawer-backdrop {
    display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.55); z-index: 30;
  }
  #drawer {
    position: fixed; top: 0; left: -300px; width: 280px; max-width: 82vw; height: 100dvh;
    background: #1e293b; border-right: 1px solid #334155; z-index: 40;
    display: flex; flex-direction: column; transition: left 0.2s ease;
  }
  #drawer.open { left: 0; }
  .drawer-top {
    padding: 12px; border-bottom: 1px solid #334155; display: flex; flex-direction: column; gap: 8px;
  }
  .btn-new-chat {
    background: #2563eb; color: #fff; border: none; border-radius: 8px;
    padding: 10px 12px; font-weight: bold; cursor: pointer; text-align: left; font-size: 14px;
  }
  .drawer-section-title {
    padding: 10px 14px 6px; font-size: 12px; color: #94a3b8; font-weight: bold;
  }
  #session-list {
    flex: 1; overflow-y: auto; padding: 4px 8px 12px; display: flex; flex-direction: column; gap: 6px;
  }
  .session-item {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 9px 10px; border-radius: 8px; background: #0f172a; border: 1px solid #334155;
    cursor: pointer; font-size: 13px;
  }
  .session-item.active { border-color: #38bdf8; background: #172554; }
  .session-title {
    flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
  }
  .session-del {
    flex-shrink: 0; background: #334155; color: #f87171; border: none; cursor: pointer;
    font-size: 14px; padding: 4px 8px; border-radius: 6px;
  }
  #chat {
    flex: 1; min-height: 0; overflow-y: auto; padding: 14px;
    display: flex; flex-direction: column; gap: 10px;
  }
  .msg {
    max-width: 85%; padding: 10px 12px; border-radius: 12px;
    white-space: pre-wrap; word-wrap: break-word; line-height: 1.4;
  }
  .user { align-self: flex-end; background: #2563eb; color: #fff; }
  .bot { align-self: flex-start; background: #1e293b; border: 1px solid #334155; }
  .meta { font-size: 11px; color: #94a3b8; margin-top: 6px; }
  #attachment-bar {
    flex-shrink: 0;
    display: none; padding: 6px 12px; background: #1e293b; border-top: 1px solid #334155;
    font-size: 12px; color: #cbd5e1; align-items: center; justify-content: space-between;
  }
  #plus-menu {
    display: none; position: fixed; bottom: 72px; left: 12px;
    background: #1e293b; border: 1px solid #475569; border-radius: 10px;
    padding: 6px; flex-direction: column; gap: 4px; z-index: 25;
  }
  #plus-menu button {
    background: #334155; color: #fff; border: none; padding: 8px 12px;
    border-radius: 8px; text-align: left; cursor: pointer; font-size: 13px;
  }
  footer {
    flex-shrink: 0;
    padding: 10px; background: #1e293b; border-top: 1px solid #334155;
    display: flex; gap: 8px; align-items: center; z-index: 15;
  }
  .btn {
    border: none; border-radius: 8px; padding: 10px 12px; cursor: pointer;
    font-weight: bold; color: #fff; background: #334155; flex-shrink: 0;
  }
  .btn-menu { padding: 8px 11px; font-size: 16px; background: #334155; }
  .btn-plus { font-size: 18px; padding: 8px 13px; background: #0ea5e9; }
  .btn-send { background: #16a34a; }
  .btn-clear { background: #dc2626; }
  #prompt {
    flex: 1; min-width: 0; padding: 10px; border-radius: 8px; border: 1px solid #475569;
    background: #0f172a; color: #fff; font-size: 14px;
  }
</style>
</head>
<body>
  <div id="drawer-backdrop" onclick="closeDrawer()"></div>
  <aside id="drawer">
    <div class="drawer-top">
      <button type="button" class="btn-new-chat" onclick="createNewSession(true)">+ Yeni sohbet</button>
    </div>
    <div class="drawer-section-title">Sohbetler</div>
    <div id="session-list"></div>
  </aside>

  <div class="app-shell">
    <header>
      <div class="header-left">
        <button type="button" class="btn btn-menu" onclick="openDrawer()" title="Sohbetler">☰</button>
        <h1 id="current-title">Webyapayzeka</h1>
      </div>
      <button type="button" class="btn btn-clear" onclick="clearCurrentChat()">Temizle</button>
    </header>

    <div id="chat"></div>

    <div id="plus-menu">
      <button type="button" onclick="triggerInput('camera')">📷 Kamera</button>
      <button type="button" onclick="triggerInput('gallery')">🖼️ Galeri</button>
      <button type="button" onclick="triggerInput('file')">📄 Dosya</button>
    </div>

    <input type="file" id="input-camera" accept="image/*" capture="environment" style="display:none" onchange="handleFileSelect(event)" />
    <input type="file" id="input-gallery" accept="image/*" style="display:none" onchange="handleFileSelect(event)" />
    <input type="file" id="input-file" accept=".txt,.md,.csv,.json,.py,.html,.log" style="display:none" onchange="handleFileSelect(event)" />

    <div id="attachment-bar">
      <span id="attachment-name"></span>
      <button type="button" class="btn" style="padding:4px 8px;font-size:11px;background:#dc2626" onclick="clearAttachment()">Kaldır</button>
    </div>

    <footer>
      <button type="button" class="btn btn-plus" onclick="togglePlusMenu()">+</button>
      <input type="text" id="prompt" placeholder="Mesajını veya linkini yaz..." onkeydown="if(event.key==='Enter') sendMsg()" />
      <button type="button" class="btn btn-send" onclick="sendMsg()">Gönder</button>
    </footer>
  </div>

<script>
const STORAGE_KEY = "webyapayzeka_sessions_v2";
const ACTIVE_KEY = "webyapayzeka_active_session_v2";

let attachedData = null;
let sessions = [];
let activeSessionId = null;

function safeLoadStorage() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed : [];
  } catch (_) {
    return [];
  }
}

function saveSessions() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
    if (activeSessionId) {
      localStorage.setItem(ACTIVE_KEY, activeSessionId);
    }
  } catch (_) {
    // Depolama kotası aşılırsa en eski oturumdan itibaren kırpıp tekrar dene
    while (sessions.length > 1) {
      sessions.pop();
      try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
        if (activeSessionId && !sessions.some(s => s.id === activeSessionId)) {
          activeSessionId = sessions[0].id;
          localStorage.setItem(ACTIVE_KEY, activeSessionId);
        }
        return;
      } catch (_2) {}
    }
  }
}

function getActiveSession() {
  return sessions.find(s => s.id === activeSessionId) || null;
}

function createNewSession(shouldCloseDrawer) {
  const id = "s_" + Date.now() + "_" + Math.random().toString(36).slice(2, 7);
  const newSession = {
    id: id,
    title: "Yeni sohbet",
    updatedAt: Date.now(),
    messages: [],
    turns: []
  };
  sessions.unshift(newSession);
  activeSessionId = id;
  saveSessions();
  renderSessions();
  renderCurrentChat();
  if (shouldCloseDrawer) closeDrawer();
}

function selectSession(id) {
  if (!sessions.some(s => s.id === id)) return;
  activeSessionId = id;
  saveSessions();
  renderSessions();
  renderCurrentChat();
  closeDrawer();
}

function deleteSession(ev, id) {
  if (ev) {
    ev.preventDefault();
    ev.stopPropagation();
  }
  sessions = sessions.filter(s => s.id !== id);
  if (sessions.length === 0) {
    activeSessionId = null;
    createNewSession(false);
    return;
  }
  if (activeSessionId === id) {
    activeSessionId = sessions[0].id;
  }
  saveSessions();
  renderSessions();
  renderCurrentChat();
}

function openDrawer() {
  document.getElementById("drawer").classList.add("open");
  document.getElementById("drawer-backdrop").style.display = "block";
  renderSessions();
}

function closeDrawer() {
  document.getElementById("drawer").classList.remove("open");
  document.getElementById("drawer-backdrop").style.display = "none";
  document.getElementById("plus-menu").style.display = "none";
}

function renderSessions() {
  const list = document.getElementById("session-list");
  list.innerHTML = "";
  sessions.forEach(s => {
    const item = document.createElement("div");
    item.className = "session-item" + (s.id === activeSessionId ? " active" : "");
    item.addEventListener("click", function() {
      selectSession(s.id);
    });

    const title = document.createElement("div");
    title.className = "session-title";
    title.textContent = (s.title && s.title.trim()) ? s.title : "Yeni sohbet";

    const delBtn = document.createElement("button");
    delBtn.type = "button";
    delBtn.className = "session-del";
    delBtn.title = "Sohbeti sil";
    delBtn.textContent = "🗑";
    delBtn.addEventListener("click", function(ev) {
      deleteSession(ev, s.id);
    });

    item.appendChild(title);
    item.appendChild(delBtn);
    list.appendChild(item);
  });
}

function renderCurrentChat() {
  const s = getActiveSession();
  const chat = document.getElementById("chat");
  const titleEl = document.getElementById("current-title");
  chat.innerHTML = "";
  if (!s) {
    titleEl.textContent = "Webyapayzeka";
    return;
  }
  titleEl.textContent = (s.title && s.title.trim()) ? s.title : "Webyapayzeka";
  const msgs = Array.isArray(s.messages) ? s.messages : [];
  msgs.forEach(m => {
    appendMessageDOM(m.role, m.text, m.meta || "");
  });
  chat.scrollTop = chat.scrollHeight;
}

function togglePlusMenu() {
  const menu = document.getElementById("plus-menu");
  menu.style.display = (menu.style.display === "flex") ? "none" : "flex";
}

function triggerInput(kind) {
  document.getElementById("plus-menu").style.display = "none";
  const el = document.getElementById("input-" + kind);
  if (el) el.click();
}

function clearAttachment() {
  attachedData = null;
  document.getElementById("attachment-bar").style.display = "none";
  document.getElementById("attachment-name").textContent = "";
}

function handleFileSelect(event) {
  const file = event.target.files && event.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  if (file.type && file.type.startsWith("image/")) {
    reader.onload = function(e) {
      const resultStr = String(e.target.result || "");
      const base64Clean = resultStr.indexOf(",") >= 0 ? resultStr.split(",")[1] : resultStr;
      attachedData = {
        kind: "image",
        name: file.name,
        mime_type: file.type || "image/jpeg",
        data: base64Clean
      };
      showAttachment(file.name);
    };
    reader.readAsDataURL(file);
  } else {
    reader.onload = function(e) {
      attachedData = {
        kind: "text",
        name: file.name,
        text: String(e.target.result || "")
      };
      showAttachment(file.name);
    };
    reader.readAsText(file, "UTF-8");
  }
  event.target.value = "";
}

function showAttachment(name) {
  document.getElementById("attachment-name").textContent = "Ekli: " + name;
  document.getElementById("attachment-bar").style.display = "flex";
}

function appendMessageDOM(role, text, metaText) {
  const chat = document.getElementById("chat");
  const div = document.createElement("div");
  div.className = "msg " + role;
  div.textContent = text;
  if (metaText) {
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = metaText;
    div.appendChild(meta);
  }
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
}

function recordMessage(role, text, metaText) {
  const s = getActiveSession();
  if (!s) return;
  if (!Array.isArray(s.messages)) s.messages = [];
  s.messages.push({ role: role, text: text, meta: metaText || "" });
  if (role === "user" && (!s.title || s.title === "Yeni sohbet")) {
    const cleanTitle = text.replace(/\[[^\]]+\]/g, "").trim() || text;
    s.title = cleanTitle.slice(0, 38) || "Yeni sohbet";
    document.getElementById("current-title").textContent = s.title;
  }
  s.updatedAt = Date.now();
  saveSessions();
  renderSessions();
}

async function sendMsg() {
  const input = document.getElementById("prompt");
  const text = input.value.trim();
  if (!text && !attachedData) return;

  let s = getActiveSession();
  if (!s) {
    createNewSession(false);
    s = getActiveSession();
  }

  const userLabel = attachedData
    ? (text ? text + " [" + attachedData.name + "]" : "[" + attachedData.name + "]")
    : text;
  appendMessageDOM("user", userLabel, "");
  recordMessage("user", userLabel, "");

  const currentAttachment = attachedData;
  const payload = {
    message: text,
    attachment: currentAttachment,
    history: (s && Array.isArray(s.turns)) ? s.turns : []
  };

  input.value = "";
  clearAttachment();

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
      const errMsg = "Sunucu JSON dışı yanıt döndürdü (HTTP " + res.status + ").";
      appendMessageDOM("bot", errMsg, "");
      recordMessage("bot", errMsg, "");
      return;
    }

    if (!res.ok || data.error) {
      const errMsg = "Hata: " + (data.error || ("HTTP " + res.status));
      appendMessageDOM("bot", errMsg, "");
      recordMessage("bot", errMsg, "");
    } else {
      const meta = "Model: " + data.model;
      appendMessageDOM("bot", data.reply, meta);
      recordMessage("bot", data.reply, meta);

      if (s) {
        const storedUserText = (currentAttachment && currentAttachment.kind === "text")
          ? ((text ? text + "\n\n" : "") + "[Dosya İçeriği - " + currentAttachment.name + "]:\n" + currentAttachment.text)
          : (text || (currentAttachment ? "[Görsel: " + currentAttachment.name + "]" : ""));
        if (!Array.isArray(s.turns)) s.turns = [];
        s.turns.push({ role: "user", text: storedUserText });
        s.turns.push({ role: "model", text: data.reply });
        saveSessions();
      }
    }
  } catch (err) {
    const errMsg = "Bağlantı hatası: " + err.message;
    appendMessageDOM("bot", errMsg, "");
    recordMessage("bot", errMsg, "");
  }
}

async function clearCurrentChat() {
  const s = getActiveSession();
  if (s) {
    s.messages = [];
    s.turns = [];
    s.title = "Yeni sohbet";
    s.updatedAt = Date.now();
    saveSessions();
    renderSessions();
    renderCurrentChat();
  }
  try {
    await fetch("/clear", { method: "POST" });
  } catch (_) {}
}

(function initApp() {
  sessions = safeLoadStorage();
  const savedActive = localStorage.getItem(ACTIVE_KEY);
  if (sessions.length === 0) {
    createNewSession(false);
  } else {
    activeSessionId = sessions.some(s => s.id === savedActive) ? savedActive : sessions[0].id;
    saveSessions();
    renderSessions();
    renderCurrentChat();
  }
})();
</script>
</body>
</html>
"""

URL_PATTERN = re.compile(r"https?://[^\s<>'\"]+", re.IGNORECASE)

def fetch_url_summary(url: str) -> str:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        return ""
    try:
        resp = requests.get(
            url,
            timeout=8,
            headers={"User-Agent": "Mozilla/5.0 (compatible; WebyapayzekaBot/1.0)"}
        )
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        clean_text = " ".join(soup.get_text(separator=" ").split())
        snippet = clean_text[:4000]
        return f"\n\n[Bağlantı İçeriği - {url}]\nBaşlık: {title}\nİçerik: {snippet}"
    except Exception as e:
        return f"\n\n[Bağlantı Okunamadı - {url}: {str(e)}]"

def estimate_tokens(contents_list) -> int:
    total_chars = 0
    for item in contents_list:
        for p in getattr(item, "parts", []) or []:
            if getattr(p, "text", None):
                total_chars += len(p.text)
            elif getattr(p, "inline_data", None) and getattr(p.inline_data, "data", None):
                total_chars += len(p.inline_data.data) // 2
    return max(1, total_chars // 3)

def build_trimmed_history(raw_turns, max_tokens: int = MAX_HISTORY_TOKENS):
    built = []
    if not isinstance(raw_turns, list):
        return built
    for turn in raw_turns:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        txt = turn.get("text")
        if role in ("user", "model") and isinstance(txt, str) and txt:
            built.append(types.Content(role=role, parts=[types.Part.from_text(text=txt)]))
    while len(built) > 2 and estimate_tokens(built) > max_tokens:
        del built[:2]
    return built

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/clear", methods=["POST"])
def clear():
    return jsonify({"ok": True})

@app.route("/chat", methods=["POST"])
def chat():
    try:
        if not client:
            return jsonify({"error": "GEMINI_API_KEY tanımlı değil."}), 500

        body = request.get_json(silent=True) or {}
        user_msg = (body.get("message") or "").strip()
        attachment = body.get("attachment")
        client_history = body.get("history") or []

        found_urls = URL_PATTERN.findall(user_msg)
        has_url = len(found_urls) > 0
        model_candidates = PRO_MODELS if has_url else STANDARD_MODELS

        enriched_text = user_msg
        if has_url:
            for u in found_urls[:2]:
                enriched_text += fetch_url_summary(u)

        parts = []
        if attachment and isinstance(attachment, dict):
            kind = attachment.get("kind")
            if kind == "image" and attachment.get("data"):
                try:
                    raw_bytes = base64.b64decode(attachment["data"])
                    mime = attachment.get("mime_type") or "image/jpeg"
                    parts.append(types.Part.from_bytes(data=raw_bytes, mime_type=mime))
                except Exception as e:
                    return jsonify({"error": f"Görsel işlenemedi: {str(e)}"}), 400
            elif kind == "text" and attachment.get("text"):
                file_block = f"\n\n[Dosya İçeriği - {attachment.get('name', 'dosya')}]:\n{attachment['text']}"
                enriched_text += file_block

        if enriched_text:
            parts.append(types.Part.from_text(text=enriched_text))

        if not parts:
            return jsonify({"error": "Boş mesaj gönderilemez."}), 400

        contents = build_trimmed_history(client_history, MAX_HISTORY_TOKENS)
        contents.append(types.Content(role="user", parts=parts))

        last_error = None
        for model_name in model_candidates:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                )
                reply_text = response.text or "Yanıt üretilemedi."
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
