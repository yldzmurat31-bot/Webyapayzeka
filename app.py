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
  <div id="drawer-backdrop"></div>
  <aside id="drawer">
    <div class="drawer-top">
      <button type="button" id="btn-new-chat" class="btn-new-chat">+ Yeni sohbet</button>
    </div>
    <div class="drawer-section-title">Sohbetler</div>
    <div id="session-list"></div>
  </aside>

  <div class="app-shell">
    <header>
      <div class="header-left">
        <button type="button" id="btn-menu" class="btn btn-menu" title="Sohbetler">☰</button>
        <h1 id="current-title">Webyapayzeka</h1>
      </div>
      <button type="button" id="btn-clear" class="btn btn-clear">Temizle</button>
    </header>

    <div id="chat"></div>

    <div id="plus-menu">
      <button type="button" id="opt-camera">📷 Kamera</button>
      <button type="button" id="opt-gallery">🖼️ Galeri</button>
      <button type="button" id="opt-file">📄 Dosya</button>
    </div>

    <input type="file" id="input-camera" accept="image/*" capture="environment" style="display:none" />
    <input type="file" id="input-gallery" accept="image/*" style="display:none" />
    <input type="file" id="input-file" accept=".txt,.md,.csv,.json,.py,.html,.log" style="display:none" />

    <div id="attachment-bar">
      <span id="attachment-name"></span>
      <button type="button" id="btn-remove-att" class="btn" style="padding:4px 8px;font-size:11px;background:#dc2626">Kaldır</button>
    </div>

    <footer>
      <button type="button" id="btn-plus" class="btn btn-plus">+</button>
      <input type="text" id="prompt" placeholder="Mesajını veya linkini yaz..." />
      <button type="button" id="btn-send" class="btn btn-send">Gönder</button>
    </footer>
  </div>

<script>
(function() {
  var STORAGE_KEY = "webyapayzeka_sessions_v3";
  var ACTIVE_KEY = "webyapayzeka_active_session_v3";

  var attachedData = null;
  var sessions = [];
  var activeSessionId = null;

  function safeGet(key) {
    try {
      return window.localStorage.getItem(key);
    } catch (_) {
      return null;
    }
  }

  function safeSet(key, val) {
    try {
      window.localStorage.setItem(key, val);
      return true;
    } catch (_) {
      return false;
    }
  }

  function loadSessionsFromStorage() {
    var raw = safeGet(STORAGE_KEY);
    if (!raw) return [];
    try {
      var parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch (_) {
      return [];
    }
  }

  function saveAll() {
    var payload = JSON.stringify(sessions);
    if (safeSet(STORAGE_KEY, payload)) {
      if (activeSessionId) safeSet(ACTIVE_KEY, activeSessionId);
      return;
    }
    while (sessions.length > 1) {
      sessions.pop();
      if (safeSet(STORAGE_KEY, JSON.stringify(sessions))) {
        if (activeSessionId && !sessions.some(function(s) { return s.id === activeSessionId; })) {
          activeSessionId = sessions[0].id;
        }
        if (activeSessionId) safeSet(ACTIVE_KEY, activeSessionId);
        return;
      }
    }
  }

  function getActiveSession() {
    for (var i = 0; i < sessions.length; i++) {
      if (sessions[i].id === activeSessionId) return sessions[i];
    }
    return null;
  }

  function createNewSession(closeAfter) {
    var id = "s_" + Date.now() + "_" + Math.floor(Math.random() * 100000);
    var item = {
      id: id,
      title: "Yeni sohbet",
      updatedAt: Date.now(),
      messages: [],
      turns: []
    };
    sessions.unshift(item);
    activeSessionId = id;
    saveAll();
    renderSessions();
    renderCurrentChat();
    if (closeAfter) closeDrawer();
  }

  function selectSession(id) {
    activeSessionId = id;
    saveAll();
    renderSessions();
    renderCurrentChat();
    closeDrawer();
  }

  function deleteSession(ev, id) {
    if (ev) {
      ev.preventDefault();
      ev.stopPropagation();
    }
    sessions = sessions.filter(function(s) { return s.id !== id; });
    if (sessions.length === 0) {
      activeSessionId = null;
      createNewSession(false);
      return;
    }
    if (activeSessionId === id) {
      activeSessionId = sessions[0].id;
    }
    saveAll();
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
    var list = document.getElementById("session-list");
    list.innerHTML = "";
    for (var i = 0; i < sessions.length; i++) {
      (function(s) {
        var row = document.createElement("div");
        row.className = "session-item" + (s.id === activeSessionId ? " active" : "");
        row.onclick = function() { selectSession(s.id); };

        var title = document.createElement("div");
        title.className = "session-title";
        title.textContent = (s.title && s.title.trim()) ? s.title : "Yeni sohbet";

        var del = document.createElement("button");
        del.type = "button";
        del.className = "session-del";
        del.textContent = "🗑";
        del.onclick = function(ev) { deleteSession(ev, s.id); };

        row.appendChild(title);
        row.appendChild(del);
        list.appendChild(row);
      })(sessions[i]);
    }
  }

  function appendMessageDOM(role, text, metaText) {
    var chat = document.getElementById("chat");
    var div = document.createElement("div");
    div.className = "msg " + role;
    div.textContent = text;
    if (metaText) {
      var meta = document.createElement("div");
      meta.className = "meta";
      meta.textContent = metaText;
      div.appendChild(meta);
    }
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
  }

  function renderCurrentChat() {
    var s = getActiveSession();
    var chat = document.getElementById("chat");
    var titleEl = document.getElementById("current-title");
    chat.innerHTML = "";
    if (!s) {
      titleEl.textContent = "Webyapayzeka";
      return;
    }
    titleEl.textContent = (s.title && s.title.trim()) ? s.title : "Webyapayzeka";
    var msgs = Array.isArray(s.messages) ? s.messages : [];
    for (var i = 0; i < msgs.length; i++) {
      appendMessageDOM(msgs[i].role, msgs[i].text, msgs[i].meta || "");
    }
    chat.scrollTop = chat.scrollHeight;
  }

  function recordMessage(role, text, metaText) {
    var s = getActiveSession();
    if (!s) return;
    if (!Array.isArray(s.messages)) s.messages = [];
    s.messages.push({ role: role, text: text, meta: metaText || "" });
    if (role === "user" && (!s.title || s.title === "Yeni sohbet")) {
      var clean = text.replace(/\[[^\]]+\]/g, "").trim() || text;
      s.title = clean.slice(0, 38) || "Yeni sohbet";
      document.getElementById("current-title").textContent = s.title;
    }
    s.updatedAt = Date.now();
    saveAll();
    renderSessions();
  }

  function togglePlusMenu() {
    var menu = document.getElementById("plus-menu");
    menu.style.display = (menu.style.display === "flex") ? "none" : "flex";
  }

  function triggerInput(kind) {
    document.getElementById("plus-menu").style.display = "none";
    var el = document.getElementById("input-" + kind);
    if (el) el.click();
  }

  function clearAttachment() {
    attachedData = null;
    document.getElementById("attachment-bar").style.display = "none";
    document.getElementById("attachment-name").textContent = "";
  }

  function showAttachment(name) {
    document.getElementById("attachment-name").textContent = "Ekli: " + name;
    document.getElementById("attachment-bar").style.display = "flex";
  }

  function handleFileSelect(event) {
    var file = event.target.files && event.target.files[0];
    if (!file) return;
    var reader = new FileReader();
    if (file.type && file.type.indexOf("image/") === 0) {
      reader.onload = function(e) {
        var resStr = String(e.target.result || "");
        var idx = resStr.indexOf(",");
        var b64 = idx >= 0 ? resStr.slice(idx + 1) : resStr;
        attachedData = {
          kind: "image",
          name: file.name,
          mime_type: file.type || "image/jpeg",
          data: b64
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

  function sendMsg() {
    var input = document.getElementById("prompt");
    var text = input.value.trim();
    if (!text && !attachedData) return;

    var s = getActiveSession();
    if (!s) {
      createNewSession(false);
      s = getActiveSession();
    }

    var userLabel = attachedData
      ? (text ? text + " [" + attachedData.name + "]" : "[" + attachedData.name + "]")
      : text;

    appendMessageDOM("user", userLabel, "");
    recordMessage("user", userLabel, "");

    var currentAtt = attachedData;
    var payload = {
      message: text,
      attachment: currentAtt,
      history: (s && Array.isArray(s.turns)) ? s.turns : []
    };

    input.value = "";
    clearAttachment();

    fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    })
    .then(function(res) {
      return res.text().then(function(rawText) {
        return { status: res.status, ok: res.ok, rawText: rawText };
      });
    })
    .then(function(obj) {
      var data;
      try {
        data = JSON.parse(obj.rawText);
      } catch (_) {
        var err1 = "Sunucu JSON dışı yanıt döndürdü (HTTP " + obj.status + ").";
        appendMessageDOM("bot", err1, "");
        recordMessage("bot", err1, "");
        return;
      }

      if (!obj.ok || data.error) {
        var err2 = "Hata: " + (data.error || ("HTTP " + obj.status));
        appendMessageDOM("bot", err2, "");
        recordMessage("bot", err2, "");
      } else {
        var meta = "Model: " + data.model;
        appendMessageDOM("bot", data.reply, meta);
        recordMessage("bot", data.reply, meta);

        if (s) {
          var storedUserText = (currentAtt && currentAtt.kind === "text")
            ? ((text ? text + "\n\n" : "") + "[Dosya İçeriği - " + currentAtt.name + "]:\n" + currentAtt.text)
            : (text || (currentAtt ? "[Görsel: " + currentAtt.name + "]" : ""));
          if (!Array.isArray(s.turns)) s.turns = [];
          s.turns.push({ role: "user", text: storedUserText });
          s.turns.push({ role: "model", text: data.reply });
          saveAll();
        }
      }
    })
    .catch(function(err) {
      var err3 = "Bağlantı hatası: " + (err && err.message ? err.message : String(err));
      appendMessageDOM("bot", err3, "");
      recordMessage("bot", err3, "");
    });
  }

  function clearCurrentChat() {
    var s = getActiveSession();
    if (s) {
      s.messages = [];
      s.turns = [];
      s.title = "Yeni sohbet";
      s.updatedAt = Date.now();
      saveAll();
      renderSessions();
      renderCurrentChat();
    }
    fetch("/clear", { method: "POST" }).catch(function() {});
  }

  document.getElementById("drawer-backdrop").onclick = closeDrawer;
  document.getElementById("btn-new-chat").onclick = function() { createNewSession(true); };
  document.getElementById("btn-menu").onclick = openDrawer;
  document.getElementById("btn-clear").onclick = clearCurrentChat;
  document.getElementById("btn-plus").onclick = togglePlusMenu;
  document.getElementById("opt-camera").onclick = function() { triggerInput("camera"); };
  document.getElementById("opt-gallery").onclick = function() { triggerInput("gallery"); };
  document.getElementById("opt-file").onclick = function() { triggerInput("file"); };
  document.getElementById("btn-remove-att").onclick = clearAttachment;
  document.getElementById("btn-send").onclick = sendMsg;

  document.getElementById("input-camera").onchange = handleFileSelect;
  document.getElementById("input-gallery").onchange = handleFileSelect;
  document.getElementById("input-file").onchange = handleFileSelect;

  document.getElementById("prompt").onkeydown = function(ev) {
    if (ev && ev.key === "Enter") {
      ev.preventDefault();
      sendMsg();
    }
  };

  sessions = loadSessionsFromStorage();
  var savedActive = safeGet(ACTIVE_KEY);
  if (sessions.length === 0) {
    createNewSession(false);
  } else {
    var exists = sessions.some(function(s) { return s.id === savedActive; });
    activeSessionId = exists ? savedActive : sessions[0].id;
    saveAll();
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
        
