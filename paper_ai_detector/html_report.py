"""Single-file, offline HTML and SVG report (v2.0.0: HoloCadence-1D v3.0 + ProseShield v2.3/v2.2).
Source text is always HTML-escaped.
"""
from html import escape
from itertools import groupby

from . import __version__
from .engine import ELEVATED, HIGH, HUMAN

CSS = """
:root{color-scheme:light;--ink:#16243b;--muted:#526178;--indigo:#1F3A73;--ochre:#C85A17;--line:#d5dce8;--paper:#FCFCFD;--red:#9e2831;--amber:#9a5208}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.55 'Segoe UI',system-ui,sans-serif}main,header>div{max-width:1200px;margin:auto;padding:24px}header{background:linear-gradient(135deg,#172d5a 0%,#1F3A73 68%,#284b8f 100%);color:white;border-bottom:4px solid var(--ochre)}header h1{font:clamp(28px,3.8vw,46px)/1.14 Georgia,'Times New Roman',serif;margin:.3em 0;overflow-wrap:anywhere}header p{color:#dbe5f8;margin:.3em 0}.badges{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:12.5px;font-weight:600;background:rgba(255,255,255,.15);color:#fff;border:1px solid rgba(255,255,255,.28)}.badge.alert{background:#C85A17;border-color:#f09862}.badge.clean{background:rgba(36,158,112,.28);border-color:rgba(136,235,194,.45)}nav{display:flex;flex-wrap:wrap;gap:18px;margin-top:14px}nav a{color:white;text-decoration:none;border-bottom:1px solid rgba(255,255,255,.4)}a{color:var(--indigo)}h2{font:28px Georgia,'Times New Roman',serif;margin:32px 0 12px;color:#172d5a}h3{margin:20px 0 4px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}.card,article,figure,aside,details{border:1px solid var(--line);background:white;padding:16px;border-radius:7px;box-shadow:0 1px 2px rgba(22,36,59,.03)}.card strong{display:block;font-size:21px;margin:3px 0;color:#15284c}.muted,small,figcaption{color:var(--muted)}aside{margin:16px 0;border-left:4px solid var(--indigo)}aside.lex{border-left-color:var(--ochre);background:#fffcf9}figure{margin:0}.scroll{overflow-x:auto}svg{width:100%;min-width:640px;height:auto}table{border-collapse:collapse;width:100%;background:white}td,th{text-align:left;border-bottom:1px solid var(--line);padding:9px;vertical-align:top}th{font-size:13px;color:#334669;background:#f6f8fc}button,select,input,textarea{font:inherit}button{cursor:pointer;color:white;background:var(--indigo);border:0;padding:8px 16px;border-radius:5px;font-weight:600}button:hover{background:#162b57}details{margin:8px 0}summary{cursor:pointer;font-weight:600}.hi{background:#ffd2d5;color:#5c0c14}.el{background:#ffe8b3;color:#5c3d00}article{max-width:92ch;margin:14px auto}article p{font:18px/1.8 Georgia,'Times New Roman',serif}article span:target{outline:3px solid var(--ochre)}article span{scroll-margin-top:50px}.plain .hi,.plain .el{background:transparent;color:inherit}.tag{font-size:.85em;padding:3px 8px;border-radius:4px}.legend{display:flex;gap:14px;flex-wrap:wrap;align-items:center}code{font-size:.9em;background:#f2f5fa;padding:1px 5px;border-radius:3px}form{background:white;padding:24px;border:1px solid var(--line);border-radius:7px}label{display:block;margin:12px 0 4px;font-weight:600}.checkline{display:flex;align-items:center;gap:8px;margin-top:14px;font-weight:500}textarea{width:100%;padding:12px}input[type=file],select{max-width:100%;padding:6px}@media print{nav,button{display:none}header{background:white;color:black;border-bottom:2px solid black}.badge{color:black;border-color:#666}.scroll{overflow:visible}details{break-inside:avoid}}
"""

LABELS = {
    HIGH: "High · 1% cutoff",
    ELEVATED: "Elevated · 5% cutoff",
    HUMAN: "Human-consistent",
    "INSUFFICIENT_LENGTH": "Insufficient length",
    "TOO_SHORT": "Too short",
}


def esc(x):
    return escape(str(x), quote=True)


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def num(value):
    return "—" if value is None else f"{value:.2f}"


def color(t):
    return "hi" if t == HIGH else "el" if t == ELEVATED else ""


def chart(loc):
    rows = loc["sentences"]
    if not loc["windows"]:
        return "<p>Four eligible sentences are required for a probability profile.</p>"
    n = len(rows)
    x = lambda i: 55 + (i - 1) * 865 / max(1, n - 1)
    y = lambda p: 200 - p * 170
    parts = ['<svg viewBox="0 0 1020 238" role="img" aria-label="Peak covering-window probability by sentence">']
    for seg in loc["segments"]:
        left, right = x(max(1, seg["sent_start"] - 0.5)), x(min(n, seg["sent_end"] + 0.5))
        parts.append(f'<rect x="{left:.2f}" y="30" width="{right - left:.2f}" height="170" fill="#fae2cc"/>')
    for p in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<path d="M55 {y(p)}H920" stroke="#dfe5ef"/><text x="4" y="{y(p) + 4}" font-size="12">{p:.0%}</text>')
    for sec in loc["section_scores"]:
        if sec["sent_start"]:
            left = x(sec["sent_start"])
            parts.append(
                f'<path d="M{left:.2f} 30V200" stroke="#98a6be" stroke-dasharray="2 4"><title>{esc(sec["section"])}</title></path>'
            )
    for rate, ink in ((1, "#9e2831"), (5, "#C85A17")):
        p = loc[f"threshold_{rate}pct_fpr"]
        if p is not None:
            parts.append(
                f'<path d="M55 {y(p):.2f}H920" stroke="{ink}" stroke-dasharray="7 5"/>'
                f'<text x="927" y="{y(p) + 4:.2f}" fill="{ink}" font-size="12">{rate}% FPR</text>'
            )
    path = " ".join(f'{x(i):.1f},{y(r["peak_ai_prob"]):.1f}' for i, r in enumerate(rows, 1) if r["peak_ai_prob"] is not None)
    parts.append(f'<polyline points="{path}" fill="none" stroke="#1F3A73" stroke-width="2.6"/>')
    switches = loc.get("switch_points") or {}
    primary_sw = (switches.get("haar") or switches.get("hybrid") or {}).get("after_sentence")
    multi_pks = [pt["after_sentence"] for pt in (switches.get("multi_peak_nms") or []) if pt.get("after_sentence") != primary_sw]
    for m_sw in multi_pks[:6]:
        parts.append(f'<path d="M{x(m_sw + 0.5):.2f} 26V200" stroke="#C85A17" stroke-width="1.3" stroke-dasharray="4 3" opacity="0.72"/>')
    if primary_sw is not None:
        parts.append(
            f'<path d="M{x(primary_sw + 0.5):.2f} 19V200" stroke="#C85A17" stroke-width="2.1"/>'
            f'<text x="{min(x(primary_sw), 805):.1f}" y="15" fill="#C85A17" font-size="12" font-weight="600">Haar switch {primary_sw}</text>'
        )
    for i in sorted({1, n, *[round(1 + (n - 1) * q / 4) for q in (1, 2, 3)]}):
        parts.append(f'<text x="{x(i):.1f}" y="222" text-anchor="middle" font-size="12">{i}</text>')
    return "".join(parts) + "</svg>"


def _lexical_addon_panel(lex):
    if not lex or not lex.get("mounted"):
        return ""
    rlhf_top = ", ".join(f"{k} ({v})" for k, v in list(lex.get("rlhf_matched_terms", {}).items())[:8]) or "none"
    eap_top = ", ".join(f"{k} ({v})" for k, v in list(lex.get("eap_matched_phrases", {}).items())[:8]) or "none"
    custom_line = ""
    if lex.get("custom_lexicon_loaded"):
        c_top = ", ".join(f"{k} ({v})" for k, v in list(lex.get("custom_matched_terms", {}).items())[:8]) or "none"
        custom_line = (
            f"<p><strong>Custom mounted lexicon ({lex['custom_lexicon_size']} terms):</strong> "
            f"{lex['custom_hits_count']} hits ({lex['custom_hits_per_1k']:.2f}/1k words) — {esc(c_top)}</p>"
        )
    sent_links = ", ".join(
        f'<a href="#s{item["sentence_idx"]}">s{item["sentence_idx"]}</a> ({esc("/".join(item["matched_terms"][:3]))})'
        for item in lex.get("flagged_sentences", [])[:15]
    ) or "None"
    return (
        f'<aside class="lex"><h3 style="margin-top:0">Mounted Lexical Bag-of-Words Audit · <code>{esc(lex["diagnostic_quadrant"])}</code></h3>'
        f'<p>{esc(lex["quadrant_explanation"])}</p>'
        f'<p><strong>Tier-1 Post-2023 RLHF Excess Words:</strong> {lex["rlhf_buzz_count"]} hits '
        f'({lex["rlhf_buzz_per_1k"]:.2f}/1k words) — {esc(rlhf_top)}<br>'
        f'<strong>Tier-2 Formulaic EAP / Template Phrases:</strong> {lex["eap_template_count"]} hits '
        f'({lex["eap_template_per_1k"]:.2f}/1k words) — {esc(eap_top)}</p>'
        f'{custom_line}'
        f'<p><small>Flagged lexical sentences ({lex["n_lexical_flagged_sentences"]}): {sent_links}</small></p></aside>'
    )


def report_html(result, known_source=None):
    doc = result["document_level"]
    loc = result["segment_localization"]
    gen = doc.get("generation_scores") or {}
    lex = doc.get("lexical_addon") or {"mounted": False}
    rhythm, audit = doc["rhythm_profile"], doc["homoglyph_audit"]
    switches = loc["switch_points"]
    engine_mode = result.get("engine_mode", doc.get("engine_mode", "v30"))
    genre_label = gen.get("harmonized_genre") or result.get("genre") or "Empirical_Research"
    stripped_n = gen.get("boilerplate_sections_stripped", 0)
    splice_alert = bool(doc.get("hybrid_splice_alert"))

    sw_after = (
        (switches.get("haar") or switches.get("hybrid"))["after_sentence"]
        if switches and (switches.get("haar") or switches.get("hybrid"))
        else None
    )

    kpis = [
        ("Primary verdict (" + esc(result.get("model", "HoloCadence-1D v3.0")) + ")", LABELS[doc["risk_tier"]], f'{pct(doc["routed_ai_prob"])} structural probability'),
        (
            "Tri-generation scores",
            f'v3.0 {pct(gen.get("v30_holocadence_prob"))}',
            f'Hybrid {pct(gen.get("v30_hybrid_splice_prob"))} · v2.3 {pct(gen.get("v23_calibrated_prob"))} · v2.2 {pct(gen.get("v22_routed_prob"))}',
        ),
        (
            "Genre & C1–C3 hygiene",
            genre_label.replace("_", " "),
            f'{stripped_n} boilerplate sections stripped · Nyquist z_author: {"Yes (>=24 sents)" if gen.get("nyquist_fingerprint_eligible") else "No (<24 sents)"}',
        ),
        (
            "Haar wavelet hybrid localizer",
            "Splice Alert · s" + str(sw_after) if (splice_alert and sw_after) else (f"After sentence {sw_after}" if sw_after else "—"),
            f'Haar flux {num(gen.get("v30_haar_flux"))} · {"Localized section splice detected" if splice_alert else "No localized splice jump"}',
        ),
        (
            "High-risk sentence coverage",
            pct(loc["ai_flagged_sentence_rate_1pct"]),
            f'{pct(loc["ai_flagged_sentence_rate_5pct"])} above 5% cutoff ({loc["window_sents"]}-sent window, stride {loc["stride"]})',
        ),
        (
            "Rhythm & homoglyph guard",
            f'IQR {num(rhythm["sent_len_iqr"])}w',
            f'Sink grounding {pct(rhythm["paragraph_dag_sink_grounding"])} · {"Homoglyph alert!" if audit["obfuscation_alert"] else "0 lookalikes"}',
        ),
    ]
    cards = "".join(f'<div class="card"><small>{esc(k)}</small><strong>{esc(v)}</strong><small>{esc(s)}</small></div>' for k, v, s in kpis)

    segment_rows = []
    for seg in sorted(loc["segments"], key=lambda s: -s["peak_ai_prob"]):
        segment_rows.append(
            f'<tr><td><a href="#s{seg["sent_start"]}">{seg["sent_start"]}–{seg["sent_end"]}</a></td>'
            f'<td>{esc(", ".join(seg["sections"]))}</td><td>{pct(seg["peak_ai_prob"])}</td><td>{pct(seg["mean_ai_prob"])}</td>'
            f'<td class="{color(seg["risk_tier"])}">{LABELS[seg["risk_tier"]]}</td></tr>'
            f'<tr><td colspan="5"><details><summary>Excerpt and structural cadence observations</summary><p>{esc(seg["excerpt"])}</p>'
            f'<small>{esc(" ".join(seg["structural_drivers"]))}</small></details></td></tr>'
        )
    sec_html = "".join(
        f'<tr><td>{esc(s["section"])}</td><td>{s["n_sents"]}</td><td>{pct(s["routed_ai_prob"])}</td>'
        f'<td class="{color(s["risk_tier"])}">{LABELS[s["risk_tier"]]}</td></tr>'
        for s in loc["section_scores"]
    )
    ig_mode_note = (
        "100% native HoloCadence-1D v3.0 content-lexicon-blind attribution across 12 pure cadence channels + 3 symbolic clause phases (|Σ|=48)."
        if engine_mode != "v22"
        else "Legacy ProseShield v2.2 12-channel wild structural logit attribution."
    )
    ig = "".join(
        f'<li><a href="#s{r["sentence_idx"]}">Sentence {r["sentence_idx"]}</a> · {esc(r["explanation"])} '
        f'(<code>{esc(r["dominant_channel"])}</code>, magnitude {r["magnitude"]:.3g})</li>'
        for r in loc["integrated_gradients_top5"]
    )

    sw_keys = [m for m in ("haar", "hybrid", "cusum", "block") if switches and isinstance(switches.get(m), dict)]
    nms_list = (switches or {}).get("multi_peak_nms") or []
    nms_html = (
        "<p><strong>MULTI-PEAK NMS (Haar + Posterior-Gradient, &Delta;k &ge; 4 sentences):</strong><br>"
        + "<br>".join(
            f'&bull; Peak #{pt["rank"]} after sentence {pt["after_sentence"]} (score {pt["boundary_score"]:.2f}, &Delta;p {pt["posterior_jump"]:.2f}): '
            f'{esc(pt["before_text"])} <b>│</b> {esc(pt["after_text"])}'
            for pt in nms_list
        )
        + "</p>"
        if nms_list
        else ""
    )
    contexts = (
        nms_html
        + "".join(
            f'<p><strong>{m.upper()} · after sentence {switches[m]["after_sentence"]}</strong><br>'
            f'{esc(switches[m]["before_text"])} <b>│</b> {esc(switches[m]["after_text"])}</p>'
            for m in sw_keys
        )
        if (sw_keys or nms_html)
        else "Insufficient length."
    )

    section_starts = {s["sent_start"]: s["section"] for s in loc["section_scores"] if s["sent_start"]}
    reader = []
    for _, group in groupby(loc["sentences"], lambda r: r["paragraph_idx"]):
        group = list(group)
        first = group[0]["sentence_idx"]
        if first in section_starts:
            reader.append(f"<h3>{esc(section_starts[first])}</h3>")
        reader.append("<p>")
        for r in group:
            p = r["peak_ai_prob"]
            tip = (
                f'Sentence {r["sentence_idx"]} · peak {p:.3f} · mean {r["mean_ai_prob"]:.3f} · {r["structural_driver"]}'
                if p is not None
                else "Insufficient length"
            )
            reader.append(f'<span id="s{r["sentence_idx"]}" class="{color(r["risk_tier"])}" title="{esc(tip)}">{esc(r["text"])}</span> ')
        reader.append("</p>")

    source = esc(result["source"])
    truth = ""
    if known_source is not None:
        a, b = known_source["ai_sentence_ranges"][0]
        truth = (
            f"<aside><strong>Known-source hybrid benchmark demonstration.</strong> Sentences {a}–{b} originate from synthetic prose; "
            f'sentences {b + 1}–{result["n_sentences"]} originate from pre-LLM human arXiv prose (true boundary after sentence {known_source["truth_switch_after"]}). '
            f'At the 1% cutoff, red spans cover {pct(known_source["ai_half_red_coverage"])} of the synthetic half and '
            f'{pct(known_source["human_half_red_coverage"])} of the human half.</aside>'
        )

    lang_code = result.get("language") or doc.get("language") or "en"
    lang_label = {"en": "English (en)", "zh": "Chinese (zh)", "zh-en": "Bilingual (zh-en)"}.get(lang_code, lang_code)
    badges_html = (
        f'<div class="badges">'
        f'<span class="badge">HoloCadence-1D v3.0 + ProseShield v2.3 (v{esc(__version__)})</span>'
        f'<span class="badge">Language: {esc(lang_label)}</span>'
        f'<span class="badge">Engine: {esc(engine_mode)}</span>'
        f'<span class="badge">Genre: {esc(genre_label)}</span>'
        f'<span class="badge {"clean" if not lex.get("mounted") else "alert"}">'
        f'{"100% Content-Lexicon Blind" if not lex.get("mounted") else "Lexical Add-on Mounted: " + esc(lex["diagnostic_quadrant"])}</span>'
        + (f'<span class="badge alert">Hybrid Section Splice Alert</span>' if splice_alert else "")
        + "</div>"
    )

    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{source} · Paper AI Detector v{esc(__version__)}</title><style>{CSS}</style><header><div><p>HoloCadence-1D v3.0 + ProseShield v2.3 · Paper AI Detector v{esc(__version__)}</p>
<h1>{source}</h1>{badges_html}<p>{result['n_sentences']} sanitized narrative sentences · {esc(result['discipline'])} corridor · {stripped_n} boilerplate sections stripped</p>
<nav><a href="#profile">Wavelet &amp; window profile</a><a href="#segments">Flagged segments</a><a href="#reader">Manuscript reader</a></nav></div></header>
<main><div class="grid">{cards}</div>{truth}{_lexical_addon_panel(lex)}<aside><strong>Scientific interpretation.</strong> Core <code>HoloCadence-1D v3.0</code> operates on a 48-symbol stem-erased syntactic-prosodic alphabet and 12 pure cadence channels (zero open-class content words). The 1% and 5% cutoffs control split-conformal pre-LLM false-positive rates across harmonized genres. Automated structural triage should always be paired with domain-expert editorial review.</aside>
<h2 id="profile">Local cadence &amp; Haar changepoint profile</h2><figure><div class="scroll">{chart(loc)}</div>
<figcaption>Sentence index along the horizontal axis. The indigo curve tracks peak covering-window structural probability; shaded bands mark spans exceeding the 5% cutoff; vertical ochre line marks the Haar wavelet changepoint estimate.</figcaption></figure>
<h2 id="segments">Ranked high-AI / hybrid-spliced segments</h2><div class="scroll"><table><thead><tr><th>Sentences</th><th>Sections</th><th>Peak</th><th>Mean peak</th><th>Tier</th></tr></thead>
<tbody>{''.join(segment_rows) or '<tr><td colspan="5">No flagged segment.</td></tr>'}</tbody></table></div>
<h2>Independent section scores</h2><table><tr><th>Section</th><th>Sentences</th><th>Probability</th><th>Tier</th></tr>{sec_html}</table>
<details><summary>Haar wavelet &amp; state changepoint estimates</summary>{contexts}</details>
<details><summary>Top-5 sentence attributions · 32-step midpoint Integrated Gradients</summary><p>{esc(ig_mode_note)}</p><ol>{ig}</ol></details>
<h2 id="reader">Manuscript reader</h2><div class="legend"><span class="tag hi">Above 1% cutoff</span><span class="tag el">Above 5% cutoff</span>
<button type="button" aria-pressed="true" onclick="let a=document.querySelector('article');this.setAttribute('aria-pressed',String(!a.classList.toggle('plain')))">Toggle highlighting</button></div>
<article>{''.join(reader) or '<p>No eligible narrative sentences.</p>'}</article></main></html>"""
