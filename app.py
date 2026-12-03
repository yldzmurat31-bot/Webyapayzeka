import os
from flask import Flask, request, jsonify, render_template_string
from google import genai

app = Flask(__name__)
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

# Konuşma geçmişini basitçe tutmak için liste (sayfa yenilenince veya sunucu uyuyunca sıfırlanır)
chat_history = []

HTML_PAGE = """
<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Web AI Asistanım</title>
<style>
  body { font-family: Arial, sans-serif; background: #0f172a; color: #f8fafc; margin: 0; padding: 16px; }
  #chat { max-width: 700px; margin: 0 auto 80px auto; display: flex; flex-direction: column; gap: 10px; }
  .msg { padding: 12px 14px; border-radius: 12px; max-width: 85%; white-space: pre-wrap; }
  .user { background: #2563eb; align-self: flex-end; }
  .ai { background: #1e293b; align-self: flex-start; border: 1px solid #334155; }
  .bar { position: fixed; bottom: 0; left: 0; right: 0; background: #0f172a; padding: 10px; display: flex; gap: 8px; justify-content: center; border-top: 1px solid #1e293b; }
  input { flex: 1; max-width: 540px; padding: 12px; border-radius: 8px; border: 1px solid #334155; background: #1e293b; color: white; }
  button { padding: 12px 16px; border-radius: 8px; border: none; background: #2563eb; color: white; font-weight: bold; }
  .clear { background: #475569; }
</style>
</head>
<body>
<div id="chat"></div>
<div class="bar">
  <input id="inp" placeholder="Mesajını yaz..." />
  <button onclick="sendMsg()">Gönder</button>
  <button class="clear" onclick="clearChat()">Temizle</button>
</div>
<script>
async function sendMsg() {
  const inp = document.getElementById("inp");
  const text = inp.value.trim();
  if (!text) return;
  addBubble(text, "user");
  inp.value = "";
  const res = await fetch("/ask", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({message: text})
  });
  const data = await res.json();
  addBubble(data.reply || data.error, "ai");
}
function addBubble(text, cls) {
  const div = document.createElement("div");
  div.className = "msg " + cls;
  div.textContent = text;
  document.getElementById("chat").appendChild(div);
  window.scrollTo(0, document.body.scrollHeight);
}
async function clearChat() {
  await fetch("/clear", {method: "POST"});
  document.getElementById("chat").innerHTML = "";
}
</script>
</body>
</html>
"""

@app.route("/")
def home():
    return render_template_string(HTML_PAGE)

@app.route("/ask", methods=["POST"])
def ask():
    user_msg = (request.json or {}).get("message", "").strip()
    if not user_msg:
        return jsonify({"error": "Boş mesaj gönderilemez."}), 400
    try:
        chat_history.append(f"Kullanıcı: {user_msg}")
        prompt = "\n".join(chat_history[-40:])  # Son 40 mesajı bağlamda tut
        response = client.models.generate_content(
            model="gemini-3.8-flash",
            contents=prompt,
        )
        reply = response.text or "Yanıt alınamadı."
        chat_history.append(f"Asistan: {reply}")
        return jsonify({"reply": reply})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/clear", methods=["POST"])
def clear():
    chat_history.clear()
    return jsonify({"ok": True})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
