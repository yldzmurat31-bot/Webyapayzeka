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
HISTORY = []

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Webyapayzeka</title>
<style>
  * { box-sizing: border-box; font-family: Arial, sans-serif; }
  body {
    margin: 0; background: #0f172a; color: #f8fafc;
    display: flex; flex-direction: column; height: 100dvh; overflow: hidden;
  }
  header {
    padding: 12px 14px; background: #1e293b; border-bottom: 1px solid #334155;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }
  header h1 { margin: 0; font-size: 16px; }
  .h-actions { display: flex; gap: 8px; }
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
    font-weight: bold; color: #fff; background: #334155; touch-action: manipulation;
  }
  .btn-download { background: #2563eb; }
  .btn-plus { font-size: 18px; padding: 8px 13px; background: #0ea5e9; }
  .btn-send { background: #16a34a; }
  .btn-clear { background: #dc2626; }
  #prompt {
    flex: 1; padding: 10px; border-radius: 8px; border: 1px solid #475569;
    background: #0f172a; color: #fff; font-size: 14px;
  }
</style>
</head>
<body>
  <div id="err-box" style="display:none;background:#991b1b;color:#fff;padding:10px 12px;font-size:12px;border-bottom:2px solid #fca5a5;word-break:break-word;z-index:9999;"></div>
  <script>
    (function() {
      function showErr(msg) {
        var box = document.getElementById("err-box");
        if (!box) return;
        box.style.display = "block";
        box.textContent = "HATA: " + msg;
      }
      window.addEventListener("error", function(e) {
        showErr((e.message || "Bilinmeyen hata") + " | Satır: " + (e.lineno || "?") + ":" + (e.colno || "?"));
      });
      window.addEventListener("unhandledrejection", function(e) {
        var r = e.reason;
        showErr("Promise hatası: " + (r && r.message ? r.message : String(r)));
      });
    })();
  </script>
  
  <header>
    <h1>Webyapayzeka</h1>
    <div class="h-actions">
      <button type="button" id="btn-download" class="btn btn-download">İndir</button>
      <button type="button" id="btn-clear" class="btn btn-clear">Temizle</button>
    </div>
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

<script>
(function() {
  var attachedData = null;
  var chatEntries = [];
  var isSending = false;

  function bindClick(id, fn) {
    var el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("click", function(e) {
      e.preventDefault();
      fn(e);
    });
  }

  function togglePlusMenu() {
    var menu = document.getElementById("plus-menu");
    if (!menu) return;
    menu.style.display = (menu.style.display === "flex") ? "none" : "flex";
  }

  function triggerInput(kind) {
    var menu = document.getElementById("plus-menu");
    if (menu) menu.style.display = "none";
    var inp = document.getElementById("input-" + kind);
    if (inp) inp.click();
  }

  function clearAttachment() {
    attachedData = null;
    var bar = document.getElementById("attachment-bar");
    var nameEl = document.getElementById("attachment-name");
    if (bar) bar.style.display = "none";
    if (nameEl) nameEl.textContent = "";
  }

  function handleFileSelect(event) {
    var files = event && event.target ? event.target.files : null;
    var file = files && files[0] ? files[0] : null;
    if (!file) return;

    var reader = new FileReader();
    if (file.type && file.type.indexOf("image/") === 0) {
      reader.onload = function(e) {
        var resStr = String((e && e.target && e.target.result) || "");
        var commaIdx = resStr.indexOf(",");
        attachedData = {
          kind: "image",
          name: file.name,
          mime_type: file.type || "image/jpeg",
          data: commaIdx >= 0 ? resStr.slice(commaIdx + 1) : resStr
        };
        showAttachment(file.name);
      };
      reader.readAsDataURL(file);
    } else {
      reader.onload = function(e) {
        attachedData = {
          kind: "text",
          name: file.name,
                  text: String((e && e.target && e.target.result) || "")
      };
      showAttachment(file.name);
    };
    reader.readAsText(file, "UTF-8");
  }
  
    }
    event.target.value = "";
  }

  function showAttachment(name) {
    var bar = document.getElementById("attachment-bar");
    var nameEl = document.getElementById("attachment-name");
    if (nameEl) nameEl.textContent = "Ekli: " + name;
    if (bar) bar.style.display = "flex";
  }

  function appendMessage(role, text, metaText) {
    var chat = document.getElementById("chat");
    if (!chat) return;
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
    chatEntries.push({ role: role, text: text });
  }

  function downloadTxt() {
    if (!chatEntries.length) return;
    var lines = chatEntries.map(function(item) {
      var speaker = item.role === "user" ? "Sen" : "Webyapayzeka";
      return speaker + ":\n" + item.text;
    });
    var blob = new Blob([lines.join("\n\n----------------------------------------\n\n")], {
      type: "text/plain;charset=utf-8"
    });
    var url = URL.createObjectURL(blob);
    var link = document.createElement("a");
    var stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");
    link.href = url;
    link.download = "webyapayzeka_" + stamp + ".txt";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    setTimeout(function() { URL.revokeObjectURL(url); }, 1000);
  }

  function sendMsg() {
    if (isSending) return;
    var input = document.getElementById("prompt");
    if (!input) return;
    var text = input.value.trim();
    if (!text && !attachedData) return;

    isSending = true;
    var userLabel = attachedData ? (text ? text + " [" + attachedData.name + "]" : "[" + attachedData.name + "]") : text;
    appendMessage("user", userLabel, "");

    var payload = {
      message: text,
      attachment: attachedData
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
        return { ok: res.ok, status: res.status, rawText: rawText };
      });
    })
    .then(function(obj) {
      var data;
      try {
        data = JSON.parse(obj.rawText);
      } catch (_) {
        appendMessage("bot", "Sunucu JSON dışı yanıt döndürdü (HTTP " + obj.status + ").", "");
        return;
      }

      if (!obj.ok || data.error) {
        appendMessage("bot", "Hata: " + (data.error || ("HTTP " + obj.status)), "");
      } else {
        appendMessage("bot", data.reply, "Model: " + data.model);
      }
    })
    .catch(function(err) {
      appendMessage("bot", "Bağlantı hatası: " + (err && err.message ? err.message : String(err)), "");
    })
    .finally(function() {
      isSending = false;
    });
  }

  function clearChat() {
    fetch("/clear", { method: "POST" }).catch(function() {});
    var chat = document.getElementById("chat");
    if (chat) chat.innerHTML = "";
    chatEntries.length = 0;
  }

  bindClick("btn-download", downloadTxt);
  bindClick("btn-clear", clearChat);
  bindClick("btn-plus", togglePlusMenu);
  bindClick("opt-camera", function() { triggerInput("camera"); });
  bindClick("opt-gallery", function() { triggerInput("gallery"); });
  bindClick("opt-file", function() { triggerInput("file"); });
  bindClick("btn-remove-att", clearAttachment);
  bindClick("btn-send", sendMsg);

  var camInp = document.getElementById("input-camera");
  var galInp = document.getElementById("input-gallery");
  var filInp = document.getElementById("input-file");
  var promptInp = document.getElementById("prompt");

  if (camInp) camInp.addEventListener("change", handleFileSelect);
  if (galInp) galInp.addEventListener("change", handleFileSelect);
  if (filInp) filInp.addEventListener("change", handleFileSelect);
  if (promptInp) {
    promptInp.addEventListener("keydown", function(e) {
      if (e && e.key === "Enter") {
        e.preventDefault();
        sendMsg();
      }
    });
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

def trim_history_to_budget(max_tokens: int = MAX_HISTORY_TOKENS):
    while len(HISTORY) > 2 and estimate_tokens(HISTORY) > max_tokens:
        del HISTORY[:2]

@app.route("/")
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route("/clear", methods=["POST"])
def clear():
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
            if kind == "image" and attachment.get("data"):
                try:
                    raw_bytes = base64.b64decode(attachment["data"])
                    mime = attachment.get("mime_type") or "image/jpeg"
                    img_part = types.Part.from_bytes(data=raw_bytes, mime_type=mime)
                    parts.append(img_part)
                    history_user_parts.append(img_part)
                except Exception as e:
                    return jsonify({"error": f"Görsel işlenemedi: {str(e)}"}), 400
            elif kind == "text" and attachment.get("text"):
                file_block = f"\n\n[Dosya İçeriği - {attachment.get('name', 'dosya')}]:\n{attachment['text']}"
                enriched_text += file_block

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
        
