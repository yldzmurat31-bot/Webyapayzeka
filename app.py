import os
import re
from urllib.parse import urlparse
import requests
from bs4 import BeautifulSoup
from flask import Flask, request, jsonify, render_template_string
from google import genai
from google.genai import types

app = Flask(__name__)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Otomatik geçiş yapılacak model listesi (sırayla denenir)
MODELS = [
    "gemini-2.5-flash",
    "gemini-2.5-flash-lite",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
]

# Konuşma geçmişini basitçe tutmak için liste (sayfa yenilenince veya sunucu uyuyunca sıfırlanır)
chat_history = []

TEXT_EXTENSIONS = (
    ".txt", ".py", ".csv", ".json", ".md", ".log", ".xml", ".yaml", ".yml", ".html", ".css", ".js"
)

URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)

HTML_PAGE = """
<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Web AI Asistanım</title>
<style>
  body { font-family: Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 16px; }
  #chat { max-width: 700px; margin: 0 auto 105px auto; display: flex; flex-direction: column; gap: 10px; }
  .msg { padding: 12px 14px; border-radius: 12px; max-width: 85%; white-space: pre-wrap; word-break: break-word; }
  .user { background: #2563eb; align-self: flex-end; }
  .ai { background: #1e293b; align-self: flex-start; border: 1px solid #334155; }
  .meta { font-size: 11px; color: #94a3b8; margin-top: 6px; }
  .attach-badge { display: inline-block; font-size: 12px; background: rgba(15, 23, 42, 0.45); padding: 4px 8px; border-radius: 6px; margin-bottom: 6px; }
  .bar { position: fixed; bottom: 0; left: 0; right: 0; background: #0f172a; padding: 10px; display: flex; gap: 8px; justify-content: center; align-items: center; border-top: 1px solid #1e293b; }
  input[type="text"], #inp { flex: 1; max-width: 500px; padding: 12px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: white; }
  button { padding: 12px 14px; border-radius: 8px; border: none; background: #2563eb; color: white; font-weight: bold; cursor: pointer; }
  .plus-btn { background: #334155; font-size: 18px; line-height: 1; padding: 10px 14px; }
  .clear { background: #475569; }
  #attachmentPreview { position: fixed; bottom: 64px; left: 50%; transform: translateX(-50%); background: #1e293b; border: 1px solid #334155; padding: 6px 12px; border-radius: 8px; font-size: 12px; color: #e2e8f0; display: none; gap: 8px; align-items: center; max-width: 92%; z-index: 20; }
  #attachmentPreview button { padding: 2px 8px; font-size: 12px; background: #ef4444; }
  .menu-backdrop { position: fixed; inset: 0; background: rgba(0, 0, 0, 0.5); display: none; z-index: 30; }
  .picker-menu { position: fixed; bottom: 0; left: 0; right: 0; background: #1e293b; border-top-left-radius: 16px; border-top-right-radius: 16px; padding: 16px; display: none; flex-direction: column; gap: 10px; z-index: 40; }
  .picker-item { background: #0f172a; color: #f8fafc; border: 1px solid #334155; padding: 14px; border-radius: 10px; text-align: left; font-size: 15px; display: flex; align-items: center; gap: 10px; }
  .picker-cancel { background: #475569; text-align: center; justify-content: center; }
</style>
</head>
<body>
<div id="chat"></div>

<div id="attachmentPreview">
  <span id="attachmentLabel"></span>
  <button onclick="clearAttachment()">Kaldır</button>
</div>

<div class="bar">
  <button type="button" class="plus-btn" onclick="openPickerMenu()">+</button>
  <input id="inp" placeholder="Mesajını veya linkini yaz..." />
  <button type="button" onclick="sendMsg()">Gönder</button>
  <button type="button" class="clear" onclick="clearChat()">Temizle</button>
</div>

<input type="file" id="cameraInput" accept="image/*" capture="environment" style="display:none" onchange="onFileSelected(event)" />
<input type="file" id="galleryInput" accept="image/*" style="display:none" onchange="onFileSelected(event)" />
<input type="file" id="docInput" accept=".txt,.py,.csv,.json,.md,.log,.xml,.yaml,.yml,.html,.css,.js,text/*" style="display:none" onchange="onFileSelected(event)" />

<div id="menuBackdrop" class="menu-backdrop" onclick="closePickerMenu()"></div>
<div id="pickerMenu" class="picker-menu">
  <button type="button" class="picker-item" onclick="triggerInput('cameraInput')">📷 Kamera</button>
  <button type="button" class="picker-item" onclick="triggerInput('galleryInput')">🖼️ Galeri</button>
  <button type="button" class="picker-item" onclick="triggerInput('docInput')">📎 Dosyalar (.txt, .py, .csv vb.)</button>
  <button type="button" class="picker-item picker-cancel" onclick="closePickerMenu()">İptal</button>
</div>

<script>
let selectedFile = null;

function openPickerMenu() {
  document.getElementById("menuBackdrop").style.display = "block";
  document.getElementById("pickerMenu").style.display = "flex";
}

function closePickerMenu() {
  document.getElementById("menuBackdrop").style.display = "none";
  document.getElementById("pickerMenu").style.display = "none";
}

function triggerInput(inputId) {
  closePickerMenu();
  const el = document.getElementById(inputId);
  el.value = "";
  el.click();
}

function onFileSelected(event) {
  const file = event.target.files && event.target.files[0];
  if (!file) return;
  selectedFile = file;
  const preview = document.getElementById("attachmentPreview");
  const label = document.getElementById("attachmentLabel");
  label.textContent = "Eklenen: " + file.name;
  preview.style.display = "flex";
}

function clearAttachment() {
  selectedFile = null;
  document.getElementById("attachmentPreview").style.display = "none";
  document.getElementById("attachmentLabel").textContent = "";
}

async function sendMsg() {
  const inp = document.getElementById("inp");
  const text = inp.value.trim();
  if (!text && !selectedFile) return;

  const badgeText = selectedFile ? ("📎 " + selectedFile.name) : "";
  addBubble(text, "user", "", badgeText);

  const formData = new FormData();
  formData.append("message", text);
  if (selectedFile) {
    formData.append("file", selectedFile);
  }

  inp.value = "";
  clearAttachment();

  const res = await fetch("/ask", {
    method: "POST",
    body: formData
  });
  const data = await res.json();
  addBubble(data.reply || data.error, "ai", data.model);
}

function addBubble(text, cls, modelName = "", badgeText = "") {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  if (badgeText) {
    const badge = document.createElement("div");
    badge.className = "attach-badge";
    badge.textContent = badgeText;
    div.appendChild(badge);
  }
  if (text) {
    const bodyText = document.createElement("div");
    bodyText.textContent = text;
    div.appendChild(bodyText);
  }
  if (modelName) {
    const meta = document.createElement("div");
    meta.className = "meta";
    meta.textContent = "Model: " + modelName;
    div.appendChild(meta);
  }
  document.getElementById("chat").appendChild(div);
  window.scrollTo(0, document.body.scrollHeight);
}

async function clearChat() {
  await fetch("/clear", {method: "POST"});
  document.getElementById("chat").innerHTML = "";
  clearAttachment();
}

document.getElementById("inp").addEventListener("keydown", function(e) {
  if (e.key === "Enter") {
    e.preventDefault();
    sendMsg();
  }
});
</script>
</body>
</html>
"""

def extract_urls(text: str):
    if not text:
        return []
    found = URL_PATTERN.findall(text)
    cleaned = []
    for u in found:
        u = u.rstrip(").,;!?]}>\"'")
        parsed = urlparse(u)
        if parsed.scheme in ("http", "https") and parsed.netloc:
            if u not in cleaned:
                cleaned.append(u)
    return cleaned[:3]  # En fazla 3 link tara

def fetch_url_text(url: str, max_chars: int = 25000) -> str:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Linux; Android 13; Mobile) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/124.0.0.0 Mobile Safari/537.36"
        )
    }
    try:
        resp = requests.get(url, headers=headers, timeout=12)
        resp.raise_for_status()
        content_type = (resp.headers.get("Content-Type") or "").lower()

        if "text/plain" in content_type or "application/json" in content_type:
            text = resp.text.strip()
        else:
            soup = BeautifulSoup(resp.text, "html.parser")
            for tag in soup(["script", "style", "noscript", "svg", "footer", "nav", "header"]):
                tag.decompose()
            lines = [line.strip() for line in soup.get_text("\n").splitlines() if line.strip()]
            text = "\n".join(lines)

        if not text:
            return f"[Linkten içerik okunamadı veya boş sayfa: {url}]"

        if len(text) > max_chars:
            text = text[:max_chars] + "\n...[İçerik kısaltıldı]..."

        return f"--- Web Sayfası İçeriği ({url}) ---\n{text}"
    except Exception as e:
        return f"[Link taranamadı ({url}): {e}]"

def get_ordered_models(has_url: bool):
    if not has_url:
        return list(MODELS)
    pro_models = [m for m in MODELS if "pro" in m.lower()]
    other_models = [m for m in MODELS if "pro" not in m.lower()]
    return pro_models + other_models

def build_contents(prompt_text: str, uploaded_file, scraped_blocks):
    parts = []
    combined_prompt = prompt_text
    if scraped_blocks:
        combined_prompt = f"{combined_prompt}\n\n" + "\n\n".join(scraped_blocks)

    if uploaded_file and uploaded_file.filename:
        filename = uploaded_file.filename
        lower_name = filename.lower()
        raw_bytes = uploaded_file.read()
        mime_type = uploaded_file.mimetype or ""

        if mime_type.startswith("image/"):
            parts.append(types.Part.from_bytes(data=raw_bytes, mime_type=mime_type))
            parts.append(combined_prompt or "Bu görseli incele ve açıkla.")
        elif lower_name.endswith(TEXT_EXTENSIONS) or mime_type.startswith("text/"):
            decoded_text = raw_bytes.decode("utf-8", errors="replace")
            parts.append(f"{combined_prompt or 'Bu dosyayı incele.'}\n\n--- Dosya: {filename} ---\n{decoded_text}")
        else:
            parts.append(
                f"{combined_prompt or 'Dosya gönderildi.'}\n\n[Not: '{filename}' dosyası desteklenen metin/görsel formatında değil.]"
            )
    else:
        parts.append(combined_prompt)

    return parts

def generate_with_fallback(contents, has_url: bool = False):
    errors = []
    ordered_models = get_ordered_models(has_url)
    for model_name in ordered_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=contents,
            )
            if response and response.text:
                return response.text, model_name
        except Exception as e:
            errors.append(f"{model_name}: {e}")
            continue
    raise RuntimeError("Tüm modeller denendi ama yanıt alınamadı:\n" + "\n".join(errors))

@app.route("/")
def home():
    return render_template_string(HTML_PAGE)

@app.route("/ask", methods=["POST"])
def ask():
    if request.content_type and "multipart/form-data" in request.content_type:
        user_msg = (request.form.get("message") or "").strip()
        uploaded_file = request.files.get("file")
    else:
        data = request.json or {}
        user_msg = (data.get("message") or "").strip()
        uploaded_file = None

    has_file = bool(uploaded_file and uploaded_file.filename)
    if not user_msg and not has_file:
        return jsonify({"error": "Boş mesaj gönderilemez."}), 400

    urls = extract_urls(user_msg)
    has_url = len(urls) > 0
    scraped_blocks = [fetch_url_text(u) for u in urls] if has_url else []

    history_prefix = "\n".join(chat_history[-40:])
    file_note = f" [Ek dosya: {uploaded_file.filename}]" if has_file else ""
    prompt_with_history = (
        f"{history_prefix}\nKullanıcı: {user_msg}{file_note}".strip()
        if history_prefix
        else f"Kullanıcı: {user_msg}{file_note}"
    )

    contents = build_contents(prompt_with_history, uploaded_file if has_file else None, scraped_blocks)

    try:
        reply, used_model = generate_with_fallback(contents, has_url=has_url)
        chat_history.append(f"Kullanıcı: {user_msg}{file_note}")
        chat_history.append(f"Asistan: {reply}")
        return jsonify({"reply": reply, "model": used_model})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/clear", methods=["POST"])
def clear():
    chat_history.clear()
    return jsonify({"ok": True})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
