"""In-memory upload and scan dashboard using the Python standard library (v2.0.0)."""
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import PureWindowsPath

from . import __version__
from .engine import DOMAINS, GENRES, scan
from .html_report import CSS, report_html
from .ingest import from_bytes, from_text

GENRE_OPTIONS_HTML = "".join(
    f'<option value="{g}"{" selected" if g == "auto" else ""}>'
    f'{"Auto-Detect Genre (Recommended)" if g == "auto" else g.replace("_", " / ")}</option>'
    for g in GENRES
)

PAGE = (
    """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>HoloCadence-1D v3.0 · Paper AI Detector v"""
    + __version__
    + """</title><style>"""
    + CSS
    + """iframe{width:100%;height:82vh;border:1px solid var(--line);border-radius:7px}#status{min-height:1.5em;font-weight:600}.row2{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px}</style>
<header><div><p>HoloCadence-1D v3.0 + ProseShield v2.3 · Paper AI Detector v"""
    + __version__
    + """</p><h1>Scan a scientific manuscript</h1><p>100% offline CPU lexicon-blind 1D symbolic-spectral cadence triage, genre-conformal calibration, Haar wavelet hybrid localizer, and optional mountable lexical bag-of-words audit.</p></div></header>
<main><form id="scan"><label for="file">Upload a paper (.pdf, .docx, .xml, .tex, .md, .txt)</label><input type="file" id="file" accept=".pdf,.docx,.xml,.tex,.md,.txt">
<label for="text">Or paste manuscript text (English, Chinese, or Bilingual)</label><textarea id="text" rows="7" placeholder="Paste four or more English or Chinese scientific narrative sentences / 粘贴四句以上英文或中文学术正文"></textarea>
<div class="row2">
<div><label for="engine_mode">Engine</label><select id="engine_mode">
<option value="v30" selected>v3.0 HoloCadence-1D Flagship (Recommended · Lexicon-Blind + Haar Hybrid)</option>
<option value="v30_fusion">v3.0 HoloCadence-1D Tri-Generation Suite</option>
<option value="v23">v2.3 ProseShield Genre-Calibrated Residual (100k)</option>
<option value="v22">v2.2 ProseShield Legacy Reproduction</option>
</select></div>
<div><label for="genre">Manuscript Genre</label><select id="genre">"""
    + GENRE_OPTIONS_HTML
    + """</select></div>
<div><label for="discipline">Discipline Corridor</label><select id="discipline">"""
    + "".join("<option" + (" selected" if d == "CompAI" else "") + ">" + d + "</option>" for d in DOMAINS)
    + """</select></div>
<div><label for="mode">Localization Window</label><select id="mode"><option value="paragraph_adaptive">6 sentences · paragraph adaptive (multi-peak)</option><option value="floor">6 sentences · floor</option><option value="fine">10 sentences · fine</option>
<option value="min_reliable" selected>16 sentences · minimum reliable</option><option value="section">24 sentences · section</option></select></div>
</div>
<label class="checkline" for="lexical_addon"><input type="checkbox" id="lexical_addon"> Mount Lexical Bag-of-Words Add-on (RLHF Buzzwords &amp; Formulaic Template Phrases — off by default)</label>
<p style="margin-top:16px"><button id="submit">Scan paper on CPU</button></p></form><p role="status" id="status"></p><div hidden id="output"><p><a id="json" download="paper-scan.json">Download JSON Receipt</a> ·
<a id="html" download="paper-report.html">Download Offline HTML Report</a></p><iframe title="Interactive manuscript report" sandbox="allow-scripts"></iframe></div></main>
<script>
const get=id=>document.getElementById(id);
get('scan').onsubmit=async e=>{
 e.preventDefault();
 const file=get('file').files[0], text=get('text').value.trim();
 if(Boolean(file)===Boolean(text)){get('status').textContent='Choose one file or enter pasted text.';return;}
 get('submit').disabled=true;get('status').textContent='Scanning on CPU…';get('output').hidden=true;
 try{
  const payload={
   engine_mode:get('engine_mode').value,
   genre:get('genre').value,
   discipline:get('discipline').value,
   window_mode:get('mode').value,
   lexical_addon:Boolean(get('lexical_addon').checked)
  };
  if(file){payload.filename=file.name;payload.file_base64=await new Promise((resolve,reject)=>{const r=new FileReader();r.onload=()=>resolve(r.result.split(',')[1]);r.onerror=reject;r.readAsDataURL(file)});}
  else payload.text=text;
  const res=await fetch('/api/scan',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const data=await res.json();if(!res.ok)throw Error(data.error);
  for(const [id,bytes,type] of [['json',JSON.stringify(data.result,null,2),'application/json'],['html',data.html,'text/html']]){
   const a=get(id);if(a.href.startsWith('blob:'))URL.revokeObjectURL(a.href);a.href=URL.createObjectURL(new Blob([bytes],{type}));
  }
  document.querySelector('iframe').srcdoc=data.html;get('output').hidden=false;get('status').textContent='Scan complete.';
 }catch(err){get('status').textContent=err.message;}finally{get('submit').disabled=false;}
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
        if self.path == "/health":
            self.send_data(200, {"status": "ok", "device": "cpu", "version": __version__, "default_engine": "v30"})
        elif self.path == "/":
            self.send_data(200, PAGE, "text/html")
        else:
            self.send_data(404, {"error": "Unknown path"})

    def do_POST(self):
        if self.path != "/api/scan":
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
            self.send_data(200, dict(result=result, html=report_html(result)))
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
