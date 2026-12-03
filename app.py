import os
import re
import base64
import json
import time
import uuid
import threading
from urllib.parse import urlparse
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
  <input type="file" id="input-gallery" accept="image/*" style="display:none" onchange="handleFileSelect(event)" />
  <input type="file" id="input-file" accept=".pdf,.txt,.md,.csv,.json,.py,.html,.log,application/pdf,text/plain" style="display:none" onchange="handleFileSelect(event)" />

  <div id="attachment-bar">
    <span id="attachment-name"></span>
    <button class="btn" style="padding:4px 8px;font-size:11px;background:#dc2626" onclick="clearAttachment()">Kaldır</button>
  </div>

  <footer>
    <button class="btn btn-plus" onclick="togglePlusMenu()">+</button>
    <input type="text" id="prompt" placeholder="Mesajını veya linkini yaz..." onkeydown="if(event.key==='Enter') sendMsg()" />
    <button class="btn btn-send" onclick="sendMsg()">Gönder</button>
  </footer>

<script>
let attachedData = null;

function togglePlusMenu() {
  const menu = document.getElementById("plus-menu");
  menu.style.display = (menu.style.display === "flex") ? "none" : "flex";
}

function triggerInput(kind) {
  document.getElementById("plus-menu").style.display = "none";
  document.getElementById("input-" + kind).click();
}

function clearAttachment() {
  attachedData = null;
  document.getElementById("attachment-bar").style.display = "none";
  document.getElementById("attachment-name").textContent = "";
}

function handleFileSelect(event) {
  const file = event.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  const isPdf = file.type === "application/pdf" || file.name.toLowerCase().endsWith(".pdf");
  if (isPdf) {
    reader.onload = function(e) {
      attachedData = {
        kind: "pdf",
        name: file.name,
        mime_type: "application/pdf",
        data: e.target.result.split(",")[1]
      };
      showAttachment(file.name);
    };
    reader.readAsDataURL(file);
  } else if (file.type.startsWith("image/")) {
    reader.onload = function(e) {
      const base64Clean = e.target.result.split(",")[1];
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
      let content = e.target.result;
      // UTF-8 değilse (ör. Windows-1254 Türkçe .txt) yedek kodlamayla tekrar oku
      if (content.indexOf("\uFFFD") !== -1) {
        const r2 = new FileReader();
        r2.onload = function(e2) {
          attachedData = { kind: "text", name: file.name, text: e2.target.result };
          showAttachment(file.name);
        };
        r2.readAsText(file, "windows-1254");
        return;
      }
      attachedData = { kind: "text", name: file.name, text: content };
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

function appendMessage(role, text, metaText = "") {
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

async function sendMsg() {
  const input = document.getElementById("prompt");
  const text = input.value.trim();
  if (!text && !attachedData) return;

  const userLabel = attachedData ? (text ? text + " [" + attachedData.name + "]" : "[" + attachedData.name + "]") : text;
  appendMessage("user", userLabel);

  const payload = {
    message: text,
    attachment: attachedData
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
            chat["messages"].append({"role": "user", "text": user_label, "ctx": ctx_text})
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
        attachment = body.get("attachment")

        found_urls = URL_PATTERN.findall(user_msg)
        has_url = len(found_urls) > 0
        model_candidates = PRO_MODELS if has_url else STANDARD_MODELS

        enriched_text = user_msg
        if has_url:
            for u in found_urls[:2]:
                enriched_text += fetch_url_summary(u)

        parts = []
        history_user_parts = []

        if attachment and isinstance(attachment, dict):
            kind = attachment.get("kind")
            if kind in ("image", "pdf") and attachment.get("data"):
                try:
                    raw_bytes = base64.b64decode(attachment["data"])
                    if kind == "pdf":
                        mime = "application/pdf"
                    else:
                        mime = attachment.get("mime_type") or "image/jpeg"
                    img_part = types.Part.from_bytes(data=raw_bytes, mime_type=mime)
                    parts.append(img_part)
                    history_user_parts.append(img_part)
                except Exception as e:
                    return jsonify({"error": f"Dosya işlenemedi: {str(e)}"}), 400
            elif kind == "text" and attachment.get("text"):
                file_block = f"\n\n[Dosya İçeriği - {attachment.get('name', 'dosya')}]:\n{attachment['text']}"
                enriched_text += file_block

        if not enriched_text and attachment and attachment.get("kind") == "pdf":
            enriched_text = "Ekteki PDF dosyasını oku ve içeriğini özetle."

        if enriched_text:
            parts.append(types.Part.from_text(text=enriched_text))
            history_user_parts.append(types.Part.from_text(text=enriched_text))

        if not parts:
            return jsonify({"error": "Boş mesaj gönderilemez."}), 400

        trim_history_to_budget(MAX_HISTORY_TOKENS)
        contents = list(HISTORY)
        contents.append(types.Content(role="user", parts=parts))

        last_error = None
        for model_name in model_candidates:
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=contents,
                )
                reply_text = response.text or "Yanıt üretilemedi."
                HISTORY.append(types.Content(role="user", parts=history_user_parts))
                HISTORY.append(types.Content(role="model", parts=[types.Part.from_text(text=reply_text)]))
                trim_history_to_budget(MAX_HISTORY_TOKENS)
                att_name = attachment.get("name", "dosya") if isinstance(attachment, dict) else ""
                if att_name:
                    user_label = (user_msg + " [" + att_name + "]") if user_msg else "[" + att_name + "]"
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
