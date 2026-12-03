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
  .app { display: flex; flex-direction: column; height: 100dvh; width: 100%; }
  header {
    flex-shrink: 0; padding: 12px 14px; background: #1e293b; border-bottom: 1px solid #334155;
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
  }
  .h-left { display: flex; align-items: center; gap: 10px; min-width: 0; flex: 1; }
  header h1 { margin: 0; font-size: 16px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  #backdrop { display: none; position: fixed; inset: 0; background: rgba(0,0,0,0.55); z-index: 30; }
  #drawer {
    position: fixed; top: 0; left: -290px; width: 280px; max-width: 82vw; height: 100dvh;
    background: #1e293b; border-right: 1px solid #334155; z-index: 40;
    display: flex; flex-direction: column; transition: left 0.2s ease;
  }
  #drawer.open { left: 0; }
  .d-top { padding: 12px; border-bottom: 1px solid #334155; }
  .d-title { padding: 10px 14px 6px; font-size: 12px; color: #94a3b8; font-weight: bold; }
  #sessions { flex: 1; overflow-y: auto; padding: 4px 8px 12px; display: flex; flex-direction: column; gap: 6px; }
  .s-row {
    display: flex; align-items: center; justify-content: space-between; gap: 6px;
    padding: 9px 10px; border-radius: 8px; background: #0f172a; border: 1px solid #334155; font-size: 13px;
  }
  .s-row.active { border-color: #38bdf8; background: #172554; }
  .s-name { flex: 1; min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; cursor: pointer; }
  .s-del { flex-shrink: 0; background: #334155; color: #f87171; border: none; border-radius: 6px; padding: 4px 8px; cursor: pointer; }
  #chat { flex: 1; min-height: 0; overflow-y: auto; padding: 14px; display: flex; flex-direction: column; gap: 10px; }
  .msg { max-width: 85%; padding: 10px 12px; border-radius: 12px; white-space: pre-wrap; word-wrap: break-word; line-height: 1.4; }
  .user { align-self: flex-end; background: #2563eb; color: #fff; }
  .bot { align-self: flex-start; background: #1e293b; border: 1px solid #334155; }
  .meta { font-size: 11px; color: #94a3b8; margin-top: 6px; }
  #att-bar {
    flex-shrink: 0; display: none; padding: 6px 12px; background: #1e293b; border-top: 1px solid #334155;
    font-size: 12px; color: #cbd5e1; align-items: center; justify-content: space-between;
  }
  #plus-menu {
    display: none; position: fixed; bottom: 72px; left: 12px;
    background: #1e293b; border: 1px solid #475569; border-radius: 10px;
    padding: 6px; flex-direction: column; gap: 4px; z-index: 25;
  }
  #plus-menu button { background: #334155; color: #fff; border: none; padding: 8px 12px; border-radius: 8px; text-align: left; font-size: 13px; }
  footer {
    flex-shrink: 0; padding: 10px; background: #1e293b; border-top: 1px solid #334155;
    display: flex; gap: 8px; align-items: center;
  }
  .btn { border: none; border-radius: 8px; padding: 10px 12px; font-weight: bold; color: #fff; background: #334155; flex-shrink: 0; }
  .btn-blue { background: #2563eb; width: 100%; text-align: left; font-size: 14px; }
  .btn-plus { font-size: 18px; padding: 8px 13px; background: #0ea5e9; }
  .btn-send { background: #16a34a; }
  .btn-clear { background: #dc2626; }
  #prompt { flex: 1; min-width: 0; padding: 10px; border-radius: 8px; border: 1px solid #475569; background: #0f172a; color: #fff; font-size: 14px; }
</style>
</head>
<body>
<div id="backdrop"></div>
<aside id="drawer">
  <div class="d-top"><button type="button" id="b-new" class="btn btn-blue">+ Yeni sohbet</button></div>
  <div class="d-title">Sohbetler</div>
  <div id="sessions"></div>
</aside>
<div class="app">
  <header>
    <div class="h-left">
      <button type="button" id="b-menu" class="btn">☰</button>
      <h1 id="title">Webyapayzeka</h1>
    </div>
    <button type="button" id="b-clear" class="btn btn-clear">Temizle</button>
  </header>
  <div id="chat"></div>
  <div id="plus-menu">
    <button type="button" id="o-cam">📷 Kamera</button>
    <button type="button" id="o-gal">🖼️ Galeri</button>
    <button type="button" id="o-file">📄 Dosya</button>
  </div>
  <input type="file" id="f-cam" accept="image/*" capture="environment" style="display:none" />
  <input type="file" id="f-gal" accept="image/*" style="display:none" />
  <input type="file" id="f-doc" accept=".txt,.md,.csv,.json,.py,.html,.log" style="display:none" />
  <div id="att-bar">
    <span id="att-name"></span>
    <button type="button" id="b-rm-att" class="btn btn-clear" style="padding:4px 8px;font-size:11px">Kaldır</button>
  </div>
  <footer>
    <button type="button" id="b-plus" class="btn btn-plus">+</button>
    <input type="text" id="prompt" placeholder="Mesajını veya linkini yaz..." />
    <button type="button" id="b-send" class="btn btn-send">Gönder</button>
  </footer>
</div>
<script>
window.onerror = function(msg, url, line) {
  var c = document.getElementById("chat");
  if (c) {
    var d = document.createElement("div");
    d.className = "msg bot";
    d.textContent = "JS Hata (" + line + "): " + msg;
    c.appendChild(d);
  }
};
var S_KEY = "wyz_s_v5", A_KEY = "wyz_a_v5";
var att = null, list = [], curId = null;
function g(k){ try{ return localStorage.getItem(k); }catch(_){ return null; } }
function s(k,v){ try{ localStorage.setItem(k,v); }catch(_){} }
function loadL(){ try{ var x=JSON.parse(g(S_KEY)||"[]"); return Array.isArray(x)?x:[]; }catch(_){ return []; } }
function saveL(){ s(S_KEY, JSON.stringify(list)); if(curId) s(A_KEY, curId); }
function cur(){ for(var i=0;i<list.length;i++) if(list[i].id===curId) return list[i]; return null; }
function closeD(){ document.getElementById("drawer").classList.remove("open"); document.getElementById("backdrop").style.display="none"; document.getElementById("plus-menu").style.display="none"; }
function newS(c){
  var id="s_"+Date.now()+"_"+Math.floor(Math.random()*9999);
  list.unshift({id:id, title:"Yeni sohbet", messages:[], turns:[]});
  curId=id; saveL(); renderS(); renderC(); if(c) closeD();
}
function delS(ev,id){
  if(ev){ ev.preventDefault(); ev.stopPropagation(); }
  list=list.filter(function(x){ return x.id!==id; });
  if(!list.length){ curId=null; newS(false); return; }
  if(curId===id) curId=list[0].id;
  saveL(); renderS(); renderC();
}
function renderS(){
  var box=document.getElementById("sessions"); box.innerHTML="";
  for(var i=0;i<list.length;i++){ (function(item){
    var row=document.createElement("div");
    row.className="s-row"+(item.id===curId?" active":"");
    var nm=document.createElement("div");
    nm.className="s-name"; nm.textContent=item.title||"Yeni sohbet";
    nm.onclick=function(){ curId=item.id; saveL(); renderS(); renderC(); closeD(); };
    var dl=document.createElement("button");
    dl.type="button"; dl.className="s-del"; dl.textContent="🗑";
    dl.onclick=function(e){ delS(e,item.id); };
    row.appendChild(nm); row.appendChild(dl); box.appendChild(row);
  })(list[i]); }
}
function addMsg(role,txt,meta){
  var c=document.getElementById("chat"), d=document.createElement("div");
  d.className="msg "+role; d.textContent=txt;
  if(meta){ var m=document.createElement("div"); m.className="meta"; m.textContent=meta; d.appendChild(m); }
  c.appendChild(d); c.scrollTop=c.scrollHeight;
}
function renderC(){
  var sObj=cur(), c=document.getElementById("chat"), t=document.getElementById("title");
  c.innerHTML="";
  t.textContent=(sObj&&sObj.title)?sObj.title:"Webyapayzeka";
  if(!sObj||!Array.isArray(sObj.messages)) return;
  for(var i=0;i<sObj.messages.length;i++) addMsg(sObj.messages[i].role, sObj.messages[i].text, sObj.messages[i].meta||"");
}
function pushMsg(role,txt,meta){
  var sObj=cur(); if(!sObj) return;
  sObj.messages.push({role:role, text:txt, meta:meta||""});
  if(role==="user"&&(!sObj.title||sObj.title==="Yeni sohbet")){
    var clean=txt.replace(/\[[^\]]+\]/g,"").trim()||txt;
    sObj.title=clean.slice(0,38)||"Yeni sohbet";
    document.getElementById("title").textContent=sObj.title;
  }
  saveL(); renderS();
}
function clearAtt(){ att=null; document.getElementById("att-bar").style.display="none"; document.getElementById("att-name").textContent=""; }
function onFile(ev){
  var f=ev.target.files&&ev.target.files[0]; if(!f) return;
  var r=new FileReader();
  if(f.type&&f.type.indexOf("image/")===0){
    r.onload=function(e){ var s0=String(e.target.result||""); var k=s0.indexOf(",");
      att={kind:"image",name:f.name,mime_type:f.type||"image/jpeg",data:k>=0?s0.slice(k+1):s0};
      document.getElementById("att-name").textContent="Ekli: "+f.name; document.getElementById("att-bar").style.display="flex";
    }; r.readAsDataURL(f);
  } else {
    r.onload=function(e){
      att={kind:"text",name:f.name,text:String(e.target.result||"")};
      document.getElementById("att-name").textContent="Ekli: "+f.name; document.getElementById("att-bar").style.display="flex";
    }; r.readAsText(f,"UTF-8");
  }
  ev.target.value="";
}
function sendM(){
  var inp=document.getElementById("prompt"), txt=inp.value.trim();
  if(!txt&&!att) return;
  var sObj=cur(); if(!sObj){ newS(false); sObj=cur(); }
  var lbl=att?(txt?txt+" ["+att.name+"]":"["+att.name+"]"):txt;
  addMsg("user",lbl,""); pushMsg("user",lbl,"");
  var curAtt=att, h=(sObj&&Array.isArray(sObj.turns))?sObj.turns:[];
  inp.value=""; clearAtt();
  fetch("/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({message:txt,attachment:curAtt,history:h})})
  .then(function(res){ return res.text().then(function(raw){ return {ok:res.ok,st:res.status,raw:raw}; }); })
  .then(function(o){
    var data; try{ data=JSON.parse(o.raw); }catch(_){ var e1="JSON hatası (HTTP "+o.st+")"; addMsg("bot",e1,""); pushMsg("bot",e1,""); return; }
    if(!o.ok||data.error){ var e2="Hata: "+(data.error||("HTTP "+o.st)); addMsg("bot",e2,""); pushMsg("bot",e2,""); }
    else{
      var meta="Model: "+data.model; addMsg("bot",data.reply,meta); pushMsg("bot",data.reply,meta);
      if(sObj){
        var ut=(curAtt&&curAtt.kind==="text")?((txt?txt+"\n\n":"")+"[Dosya İçeriği - "+curAtt.name+"]:\n"+curAtt.text):(txt||(curAtt?"[Görsel: "+curAtt.name+"]":""));
        sObj.turns.push({role:"user",text:ut}); sObj.turns.push({role:"model",text:data.reply}); saveL();
      }
    }
  }).catch(function(err){ var e3="Bağlantı hatası: "+(err&&err.message?err.message:err); addMsg("bot",e3,""); pushMsg("bot",e3,""); });
}
document.getElementById("backdrop").onclick=closeD;
document.getElementById("b-menu").onclick=function(){ document.getElementById("drawer").classList.add("open"); document.getElementById("backdrop").style.display="block"; renderS(); };
document.getElementById("b-new").onclick=function(){ newS(true); };
document.getElementById("b-clear").onclick=function(){ var sObj=cur(); if(sObj){ sObj.messages=[]; sObj.turns=[]; sObj.title="Yeni sohbet"; saveL(); renderS(); renderC(); } fetch("/clear",{method:"POST"}).catch(function(){}); };
document.getElementById("b-plus").onclick=function(){ var m=document.getElementById("plus-menu"); m.style.display=(m.style.display==="flex")?"none":"flex"; };
document.getElementById("o-cam").onclick=function(){ document.getElementById("plus-menu").style.display="none"; document.getElementById("f-cam").click(); };
document.getElementById("o-gal").onclick=function(){ document.getElementById("plus-menu").style.display="none"; document.getElementById("f-gal").click(); };
document.getElementById("o-file").onclick=function(){ document.getElementById("plus-menu").style.display="none"; document.getElementById("f-doc").click(); };
document.getElementById("b-rm-att").onclick=clearAtt;
document.getElementById("b-send").onclick=sendM;
document.getElementById("f-cam").onchange=onFile;
document.getElementById("f-gal").onchange=onFile;
document.getElementById("f-doc").onchange=onFile;
document.getElementById("prompt").onkeydown=function(e){ if(e&&e.key==="Enter"){ e.preventDefault(); sendM(); } };
list=loadL();
if(!list.length){ newS(false); }
else{ var sa=g(A_KEY); curId=list.some(function(x){ return x.id===sa; })?sa:list[0].id; saveL(); renderS(); renderC(); }
</script>
</body>
</html>"""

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
