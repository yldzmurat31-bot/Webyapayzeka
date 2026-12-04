import os
import requests
from bs4 import BeautifulSoup
from flask import Flask, request, jsonify, render_template_string
from google import genai

app = Flask(__name__)

PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite",
]

HTML_PAGE = """<!DOCTYPE html>
<html lang="tr">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Webyapayzeka</title>
  <style>
    body { font-family: Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 16px; }
    .box { max-width: 720px; margin: 0 auto; background: #1e293b; padding: 20px; border-radius: 12px; }
    textarea { width: 100%; height: 100px; border-radius: 8px; padding: 10px; border: none; margin-bottom: 12px; box-sizing: border-box; }
    button { background: #2563eb; color: #fff; border: none; padding: 10px 18px; border-radius: 8px; cursor: pointer; }
    .reply { margin-top: 16px; white-space: pre-wrap; background: #0f172a; padding: 14px; border-radius: 8px; }
  </style>
</head>
<body>
  <div class="box">
    <h2>Webyapayzeka</h2>
    <textarea id="prompt" placeholder="Mesajini veya linkini yaz..."></textarea>
    <button onclick="sendMsg()">Gonder</button>
    <div id="reply" class="reply">Hazir.</div>
  </div>
  <script>
    async function sendMsg() {
      const prompt = document.getElementById("prompt").value.trim();
      const replyEl = document.getElementById("reply");
      if (!prompt) return;
      replyEl.textContent = "Yanitlaniyor...";
      try {
        const res = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ prompt })
        });
        const data = await res.json();
        replyEl.textContent = data.response || data.error || "Bos yanit";
      } catch (err) {
        replyEl.textContent = "Istek hatasi: " + err.message;
      }
    }
  </script>
</body>
</html>"""


def extract_link_text(text: str) -> str:
    words = text.split()
    urls = [w for w in words if w.startswith("http://") or w.startswith("https://")]
    if not urls:
        return ""
    snippets = []
    for url in urls[:2]:
        try:
            resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            soup = BeautifulSoup(resp.text, "html.parser")
            clean_text = " ".join(soup.get_text(" ", strip=True).split())
            snippets.append(f"[{url}]\n{clean_text[:1500]}")
        except Exception as exc:
            snippets.append(f"[{url}] Okunamadi: {exc}")
    return "\n\n".join(snippets)


def generate_with_fallback(prompt: str) -> str:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY ortam degiskeni tanimli degil.")

    client = genai.Client(api_key=api_key)
    link_context = extract_link_text(prompt)
    final_prompt = prompt
    if link_context:
        final_prompt = f"{prompt}\n\nBaglanti Icerigi:\n{link_context}"

    errors = []
    models_to_try = [PRIMARY_MODEL] + [m for m in FALLBACK_MODELS if m != PRIMARY_MODEL]

    for model_name in models_to_try:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=final_prompt,
            )
            if getattr(response, "text", None):
                return response.text
        except Exception as exc:
            errors.append(f"{model_name}: {exc}")

    raise RuntimeError("Tum modeller basarisiz oldu: " + " | ".join(errors))


@app.route("/", methods=["GET"])
def index():
    return render_template_string(HTML_PAGE)


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or "").strip()
    if not prompt:
        return jsonify({"error": "Lutfen bir mesaj yazin."}), 400
    try:
        answer = generate_with_fallback(prompt)
        return jsonify({"response": answer})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
