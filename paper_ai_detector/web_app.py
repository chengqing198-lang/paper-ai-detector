"""In-memory upload and scan dashboard using the Python standard library (bilingual EN/ZH)."""
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import PureWindowsPath
from urllib.parse import urlparse

from . import __version__
from .engine import DOMAINS, GENRES, scan
from .html_report import CSS, report_html
from .i18n import DISCIPLINE_LABELS, GENRE_LABELS, SUPPORTED_LANGS
from .ingest import from_bytes, from_text

GENRE_OPTIONS_HTML = "".join(
    f'<option value="{g}"{" selected" if g == "auto" else ""}>'
    f'{GENRE_LABELS["en"].get(g, g.replace("_", " / "))}</option>'
    for g in GENRES
)

DISCIPLINE_OPTIONS_HTML = "".join(
    f'<option value="{d}"{" selected" if d == "CompAI" else ""}>'
    f'{DISCIPLINE_LABELS["en"].get(d, d)}</option>'
    for d in DOMAINS
)

UI_I18N_JSON = json.dumps(
    {
        "en": {
            "page_title": f"HoloCadence-1D v3.0 · Paper AI Detector v{__version__}",
            "brand_sub": f"HoloCadence-1D v3.0 + ProseShield v2.3 · Paper AI Detector v{__version__}",
            "hero_title": "Scan a scientific manuscript",
            "hero_desc": "100% offline CPU lexicon-blind 1D symbolic-spectral cadence triage, genre-conformal calibration, Haar wavelet hybrid localizer, and optional mountable lexical bag-of-words audit.",
            "scope_tip": "Note: Both the dashboard and generated HTML reports support instant English / 中文 switching. The underlying detector is calibrated for English scientific prose (≥ 4 narrative sentences).",
            "file_label": "Upload a paper (.pdf, .docx, .xml, .tex, .md, .txt)",
            "text_label": "Or paste manuscript text",
            "text_placeholder": "Paste four or more English scientific narrative sentences",
            "engine_label": "Engine",
            "engine_opts": {
                "v30": "v3.0 HoloCadence-1D Flagship (Recommended · Lexicon-Blind + Haar Hybrid)",
                "v30_fusion": "v3.0 HoloCadence-1D Tri-Generation Suite",
                "v23": "v2.3 ProseShield Genre-Calibrated Residual (100k)",
                "v22": "v2.2 ProseShield Legacy Reproduction",
            },
            "genre_label": "Manuscript Genre",
            "genre_opts": GENRE_LABELS["en"],
            "discipline_label": "Discipline Corridor",
            "discipline_opts": DISCIPLINE_LABELS["en"],
            "window_label": "Localization Window",
            "window_opts": {
                "paragraph_adaptive": "6 sentences · paragraph adaptive (multi-peak)",
                "floor": "6 sentences · floor",
                "fine": "10 sentences · fine",
                "min_reliable": "16 sentences · minimum reliable",
                "section": "24 sentences · section",
            },
            "lexical_label": "Mount Lexical Bag-of-Words Add-on (RLHF Buzzwords & Formulaic Template Phrases — off by default)",
            "submit_btn": "Scan paper on CPU",
            "download_json": "Download JSON Receipt",
            "download_html": "Download Offline Bilingual HTML Report",
            "status_need_one": "Choose one file or enter pasted text.",
            "status_scanning": "Scanning on CPU…",
            "status_done": "Scan complete.",
        },
        "zh": {
            "page_title": f"HoloCadence-1D v3.0 · 科研论文 AI 检测工具 v{__version__}",
            "brand_sub": f"HoloCadence-1D v3.0 + ProseShield v2.3 · 科研论文 AI 检测工具 v{__version__}",
            "hero_title": "扫描科研论文手稿",
            "hero_desc": "100% 本地离线 CPU 运行：开放词类词盲的一维句法-频谱节奏初筛、跨体裁共形校准、Haar 小波混合切片定位，以及可选挂载表层词袋审查。",
            "scope_tip": "提示：界面与检测报告支持中/英双语即时切换；底层模型针对英文科研论文训练校准，请上传或粘贴英文手稿（至少 4 个正文句子）。",
            "file_label": "上传论文文件（.pdf, .docx, .xml, .tex, .md, .txt）",
            "text_label": "或直接粘贴英文论文正文",
            "text_placeholder": "请粘贴至少 4 个英文科研论文叙述句子（支持中/英切换界面，检测正文需为英文）",
            "engine_label": "检测引擎",
            "engine_opts": {
                "v30": "v3.0 HoloCadence-1D 旗舰主引擎（推荐 · 词盲 + Haar 小波混合定位）",
                "v30_fusion": "v3.0 HoloCadence-1D 三代同检融合套件",
                "v23": "v2.3 ProseShield 体裁去偏残差校准（10 万篇语料）",
                "v22": "v2.2 ProseShield 初代兼容复现",
            },
            "genre_label": "论文体裁",
            "genre_opts": GENRE_LABELS["zh"],
            "discipline_label": "学科参考走廊",
            "discipline_opts": DISCIPLINE_LABELS["zh"],
            "window_label": "局部定位滑动窗口",
            "window_opts": {
                "paragraph_adaptive": "6 句 · 段落自适应（多峰定位）",
                "floor": "6 句 · 最小下限 (floor)",
                "fine": "10 句 · 细粒度 (fine)",
                "min_reliable": "16 句 · 推荐可靠窗口 (min_reliable)",
                "section": "24 句 · 章节级 (section)",
            },
            "lexical_label": "挂载表层词袋检测插件（RLHF 高频词 & 学术套话短语库 — 默认关闭以保持绝对词盲）",
            "submit_btn": "开始本地 CPU 扫描",
            "download_json": "下载 JSON 完整结果",
            "download_html": "下载离线双语 HTML 报告",
            "status_need_one": "请上传一个文件，或粘贴一段正文（两者二选一）。",
            "status_scanning": "正在本地 CPU 上扫描分析，请稍候…",
            "status_done": "扫描完成。",
        },
    },
    ensure_ascii=False,
)

PAGE = (
    """<!doctype html><html lang="en" data-lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>HoloCadence-1D v3.0 · Paper AI Detector v"""
    + __version__
    + """</title><style>"""
    + CSS
    + """iframe{width:100%;height:82vh;border:1px solid var(--line);border-radius:7px}#status{min-height:1.5em;font-weight:600}.row2{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}</style>
<header><div>
<div class="topbar"><p id="brand_sub">HoloCadence-1D v3.0 + ProseShield v2.3 · Paper AI Detector v"""
    + __version__
    + """</p>
<div class="lang-switch" role="group" aria-label="Language"><button type="button" class="lang-btn active" data-set-lang="en">English</button><button type="button" class="lang-btn" data-set-lang="zh">中文</button></div></div>
<h1 id="hero_title">Scan a scientific manuscript</h1><p id="hero_desc">100% offline CPU lexicon-blind 1D symbolic-spectral cadence triage, genre-conformal calibration, Haar wavelet hybrid localizer, and optional mountable lexical bag-of-words audit.</p></div></header>
<main>
<aside class="note-lang" id="scope_tip">Note: Both the dashboard and generated HTML reports support instant English / 中文 switching. The underlying detector is calibrated for English scientific prose (≥ 4 narrative sentences).</aside>
<form id="scan"><label for="file" id="file_label">Upload a paper (.pdf, .docx, .xml, .tex, .md, .txt)</label><input type="file" id="file" accept=".pdf,.docx,.xml,.tex,.md,.txt">
<label for="text" id="text_label">Or paste manuscript text</label><textarea id="text" rows="7" placeholder="Paste four or more English scientific narrative sentences"></textarea>
<div class="row2">
<div><label for="engine_mode" id="engine_label">Engine</label><select id="engine_mode">
<option value="v30" selected>v3.0 HoloCadence-1D Flagship (Recommended · Lexicon-Blind + Haar Hybrid)</option>
<option value="v30_fusion">v3.0 HoloCadence-1D Tri-Generation Suite</option>
<option value="v23">v2.3 ProseShield Genre-Calibrated Residual (100k)</option>
<option value="v22">v2.2 ProseShield Legacy Reproduction</option>
</select></div>
<div><label for="genre" id="genre_label">Manuscript Genre</label><select id="genre">"""
    + GENRE_OPTIONS_HTML
    + """</select></div>
<div><label for="discipline" id="discipline_label">Discipline Corridor</label><select id="discipline">"""
    + DISCIPLINE_OPTIONS_HTML
    + """</select></div>
<div><label for="mode" id="window_label">Localization Window</label><select id="mode"><option value="paragraph_adaptive">6 sentences · paragraph adaptive (multi-peak)</option><option value="floor">6 sentences · floor</option><option value="fine">10 sentences · fine</option>
<option value="min_reliable" selected>16 sentences · minimum reliable</option><option value="section">24 sentences · section</option></select></div>
</div>
<label class="checkline" for="lexical_addon"><input type="checkbox" id="lexical_addon"><span id="lexical_label">Mount Lexical Bag-of-Words Add-on (RLHF Buzzwords &amp; Formulaic Template Phrases — off by default)</span></label>
<p style="margin-top:16px"><button id="submit">Scan paper on CPU</button></p></form><p role="status" id="status"></p><div hidden id="output"><p><a id="json" download="paper-scan.json">Download JSON Receipt</a> ·
<a id="html" download="paper-report.html">Download Offline Bilingual HTML Report</a></p><iframe id="report_frame" title="Interactive manuscript report" sandbox="allow-scripts"></iframe></div></main>
<script>
const I18N="""
    + UI_I18N_JSON
    + """;
const get=id=>document.getElementById(id);
let currentLang='en', lastStatusKey='', lastHtml='';
function updateHtmlDownload(){
 if(!lastHtml)return;
 const synced=lastHtml.replace(/<html lang="(?:zh|en)" data-lang="(?:zh|en)">/,`<html lang="${currentLang}" data-lang="${currentLang}">`);
 const a=get('html');if(a.href.startsWith('blob:'))URL.revokeObjectURL(a.href);
 a.href=URL.createObjectURL(new Blob([synced],{type:'text/html'}));
}
function applyLang(lang, persist=true){
 if(!I18N[lang])lang='en';
 currentLang=lang;
 if(persist){try{localStorage.setItem('paper_ai_detector_lang',lang);}catch(_){}}
 document.documentElement.setAttribute('lang',lang);
 document.documentElement.setAttribute('data-lang',lang);
 const t=I18N[lang];
 document.title=t.page_title;
 for(const id of ['brand_sub','hero_title','hero_desc','scope_tip','file_label','text_label','engine_label','genre_label','discipline_label','window_label','lexical_label']){
  get(id).textContent=t[id];
 }
 get('text').placeholder=t.text_placeholder;
 get('submit').textContent=t.submit_btn;
 get('json').textContent=t.download_json;
 get('html').textContent=t.download_html;
 for(const [selId,mapKey] of [['engine_mode','engine_opts'],['genre','genre_opts'],['discipline','discipline_opts'],['mode','window_opts']]){
  for(const opt of get(selId).options){if(t[mapKey][opt.value])opt.textContent=t[mapKey][opt.value];}
 }
 if(lastStatusKey&&t[lastStatusKey])get('status').textContent=t[lastStatusKey];
 document.querySelectorAll('[data-set-lang]').forEach(b=>b.classList.toggle('active',b.getAttribute('data-set-lang')===lang));
 const frame=get('report_frame');
 if(frame&&frame.contentWindow){try{frame.contentWindow.postMessage({type:'set-lang',lang},'*');}catch(_){}}
 updateHtmlDownload();
}
document.querySelectorAll('[data-set-lang]').forEach(b=>b.addEventListener('click',()=>applyLang(b.getAttribute('data-set-lang'),true)));
(function initLang(){
 const q=new URLSearchParams(location.search).get('lang');
 let saved='';try{saved=localStorage.getItem('paper_ai_detector_lang')||'';}catch(_){}
 const browserLang=((navigator.language||'').toLowerCase().startsWith('zh'))?'zh':'en';
 applyLang(I18N[q]?q:(I18N[saved]?saved:browserLang),false);
})();
get('scan').onsubmit=async e=>{
 e.preventDefault();
 const file=get('file').files[0], text=get('text').value.trim();
 if(Boolean(file)===Boolean(text)){lastStatusKey='status_need_one';get('status').textContent=I18N[currentLang].status_need_one;return;}
 get('submit').disabled=true;lastStatusKey='status_scanning';get('status').textContent=I18N[currentLang].status_scanning;get('output').hidden=true;
 try{
  const payload={
   engine_mode:get('engine_mode').value,
   genre:get('genre').value,
   discipline:get('discipline').value,
   window_mode:get('mode').value,
   lexical_addon:Boolean(get('lexical_addon').checked),
   lang:currentLang
  };
  if(file){payload.filename=file.name;payload.file_base64=await new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result.split(',')[1]);r.onerror=reject;r.readAsDataURL(file)});}
  else payload.text=text;
  const res=await fetch('/api/scan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const data=await res.json();if(!res.ok)throw Error(data.error);
  const aJson=get('json');if(aJson.href.startsWith('blob:'))URL.revokeObjectURL(aJson.href);
  aJson.href=URL.createObjectURL(new Blob([JSON.stringify(data.result,null,2)],{type:'application/json'}));
  lastHtml=data.html;
  updateHtmlDownload();
  get('report_frame').srcdoc=data.html;get('output').hidden=false;lastStatusKey='status_done';get('status').textContent=I18N[currentLang].status_done;
 }catch(err){lastStatusKey='';get('status').textContent=err.message;}finally{get('submit').disabled=false;}
};
</script></html>"""
)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def send_data(self, code, content, mime="application/json"):
        raw = content.encode("utf8") if isinstance(content, str) else json.dumps(content, allow_nan=False).encode("utf8")
        self.send_response(code)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/health":
            self.send_data(200, {"status": "ok", "device": "cpu", "version": __version__, "default_engine": "v30"})
        elif path == "/":
            self.send_data(200, PAGE, "text/html")
        else:
            self.send_data(404, {"error": "Unknown path"})

    def do_POST(self):
        if urlparse(self.path).path != "/api/scan":
            return self.send_data(404, {"error": "Unknown path"})
        if self.headers.get_content_type() != "application/json":
            return self.send_data(415, {"error": "Expected a JSON scan request"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if not 0 < n <= 96 * 1024 * 1024:
                return self.send_data(413, {"error": "Upload limit is 96 MiB of JSON"})
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict) or bool(data.get("text")) == bool(data.get("file_base64")):
                raise ValueError("Provide text or one encoded file")
            if data.get("file_base64"):
                if (
                    not isinstance(data.get("file_base64"), str)
                    or not isinstance(data.get("filename"), str)
                    or not data["filename"].strip()
                ):
                    raise ValueError("Uploaded file requires non-empty filename and base64 payload")
                raw = base64.b64decode(data["file_base64"], validate=True)
                paper = from_bytes(raw, PureWindowsPath(data["filename"]).name)
            else:
                if not isinstance(data.get("text"), str):
                    raise ValueError("text must be a string")
                paper = from_text(data["text"])
            allowed = ("discipline", "window_mode", "window_sents", "stride", "engine_mode", "genre", "lexical_addon", "custom_lexicon_path")
            result = scan(paper, **{k: data[k] for k in allowed if k in data})
            lang = data.get("lang") if data.get("lang") in SUPPORTED_LANGS else "en"
            self.send_data(200, dict(result=result, html=report_html(result, lang=lang)))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            self.send_data(400, {"error": str(exc)})
        except Exception:
            self.send_data(422, {"error": "Could not parse or score this manuscript."})


def serve(host="127.0.0.1", port=8765):
    from .engine import default_detector
    default_detector()
    with HTTPServer((host, port), Handler) as server:
        print(f"HoloCadence-1D / ProseShield v{__version__} dashboard at http://{host}:{server.server_port}/", flush=True)
        server.serve_forever()
