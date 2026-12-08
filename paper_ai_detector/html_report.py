"""Single-file, offline bilingual (EN/ZH) HTML and SVG report (HoloCadence-1D v3.0 + ProseShield v2.3/v2.2).
Source text is always HTML-escaped.
"""
from html import escape
from itertools import groupby

from . import __version__
from .engine import ELEVATED, HIGH, HUMAN
from .i18n import (
    CHANNEL_ADVICE_ZH,
    CHANNEL_LABELS_ZH,
    GENRE_LABELS,
    QUADRANT_EXPLANATIONS_ZH,
    QUADRANT_LABELS_ZH,
    SUPPORTED_LANGS,
    TIER_LABELS,
)

CSS = """
:root{color-scheme:light;--ink:#16243b;--muted:#526178;--indigo:#1F3A73;--ochre:#C85A17;--line:#d5dce8;--paper:#FCFCFD;--red:#9e2831;--amber:#9a5208}
*{box-sizing:border-box}html{scroll-behavior:smooth}body{margin:0;background:var(--paper);color:var(--ink);font:16px/1.6 'PingFang SC','Hiragino Sans GB','Microsoft YaHei','Segoe UI',system-ui,sans-serif}main,header>div{max-width:1200px;margin:auto;padding:24px}header{background:linear-gradient(135deg,#172d5a 0%,#1F3A73 68%,#284b8f 100%);color:white;border-bottom:4px solid var(--ochre)}header h1{font:clamp(26px,3.6vw,44px)/1.18 Georgia,'Times New Roman','Songti SC','PingFang SC',serif;margin:.3em 0;overflow-wrap:anywhere}header p{color:#dbe5f8;margin:.3em 0}.topbar{display:flex;justify-content:space-between;align-items:flex-start;gap:14px;flex-wrap:wrap}.lang-switch{display:inline-flex;align-items:center;background:rgba(255,255,255,.14);border:1px solid rgba(255,255,255,.32);border-radius:999px;padding:3px;gap:2px;flex-shrink:0}.lang-btn{background:transparent;color:#e8effc;border:0;border-radius:999px;padding:5px 12px;font-size:13px;font-weight:600;cursor:pointer;line-height:1.2}.lang-btn:hover{background:rgba(255,255,255,.16)}.lang-btn.active{background:#ffffff;color:#172d5a}.badges{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0}.badge{display:inline-block;padding:3px 10px;border-radius:999px;font-size:12.5px;font-weight:600;background:rgba(255,255,255,.15);color:#fff;border:1px solid rgba(255,255,255,.28)}.badge.alert{background:#C85A17;border-color:#f09862}.badge.clean{background:rgba(36,158,112,.28);border-color:rgba(136,235,194,.45)}nav{display:flex;flex-wrap:wrap;gap:18px;margin-top:14px}nav a{color:white;text-decoration:none;border-bottom:1px solid rgba(255,255,255,.4)}a{color:var(--indigo)}h2{font:26px Georgia,'Times New Roman','PingFang SC','Microsoft YaHei',serif;margin:32px 0 12px;color:#172d5a}h3{margin:20px 0 4px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}.card,article,figure,aside,details{border:1px solid var(--line);background:white;padding:16px;border-radius:7px;box-shadow:0 1px 2px rgba(22,36,59,.03)}.card strong{display:block;font-size:20px;margin:3px 0;color:#15284c}.muted,small,figcaption{color:var(--muted)}aside{margin:16px 0;border-left:4px solid var(--indigo)}aside.lex{border-left-color:var(--ochre);background:#fffcf9}aside.note-lang{border-left-color:var(--ochre);background:#fffcf9;padding:12px 16px;font-size:14px}figure{margin:0}.scroll{overflow-x:auto}svg{width:100%;min-width:640px;height:auto}table{border-collapse:collapse;width:100%;background:white}td,th{text-align:left;border-bottom:1px solid var(--line);padding:9px;vertical-align:top}th{font-size:13px;color:#334669;background:#f6f8fc}button,select,input,textarea{font:inherit}button{cursor:pointer;color:white;background:var(--indigo);border:0;padding:8px 16px;border-radius:5px;font-weight:600}button:hover{background:#162b57}details{margin:8px 0}summary{cursor:pointer;font-weight:600}.hi{background:#ffd2d5;color:#5c0c14}.el{background:#ffe8b3;color:#5c3d00}article{max-width:92ch;margin:14px auto}article p{font:18px/1.8 Georgia,'Times New Roman',serif}article span:target{outline:3px solid var(--ochre)}article span{scroll-margin-top:50px}.plain .hi,.plain .el{background:transparent;color:inherit}.tag{font-size:.85em;padding:3px 8px;border-radius:4px}.legend{display:flex;gap:14px;flex-wrap:wrap;align-items:center}code{font-size:.9em;background:#f2f5fa;padding:1px 5px;border-radius:3px}form{background:white;padding:24px;border:1px solid var(--line);border-radius:7px}label{display:block;margin:12px 0 4px;font-weight:600}.checkline{display:flex;align-items:center;gap:8px;margin-top:14px;font-weight:500}textarea{width:100%;padding:12px}input[type=file],select{max-width:100%;padding:6px}html[data-lang="zh"] .i18n-en{display:none!important}html[data-lang="en"] .i18n-zh{display:none!important}@media print{nav,button,.lang-switch{display:none}header{background:white;color:black;border-bottom:2px solid black}.badge{color:black;border-color:#666}.scroll{overflow:visible}details{break-inside:avoid}}
"""

LABELS = TIER_LABELS["en"]


def esc(x):
    return escape(str(x), quote=True)


def bi(zh, en, raw=False):
    """Wrap Chinese and English strings for instant client-side switching."""
    z = zh if raw else esc(zh)
    e = en if raw else esc(en)
    return f'<span class="i18n-zh">{z}</span><span class="i18n-en">{e}</span>'


def tier_bi(code):
    return bi(TIER_LABELS["zh"].get(code, code), TIER_LABELS["en"].get(code, code))


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def num(value):
    return "—" if value is None else f"{value:.2f}"


def color(t):
    return "hi" if t == HIGH else "el" if t == ELEVATED else ""


def chart(loc):
    rows = loc["sentences"]
    if not loc["windows"]:
        return "<p>" + bi(
            "至少需要 4 个有效正文句子才能绘制局部风险概率曲线。",
            "Four eligible sentences are required for a probability profile.",
        ) + "</p>"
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
        sx = min(x(primary_sw), 795)
        parts.append(
            f'<path d="M{x(primary_sw + 0.5):.2f} 19V200" stroke="#C85A17" stroke-width="2.1"/>'
            f'<text class="i18n-zh" x="{sx:.1f}" y="15" fill="#C85A17" font-size="12" font-weight="600">Haar 变点: 第 {primary_sw} 句后</text>'
            f'<text class="i18n-en" x="{sx:.1f}" y="15" fill="#C85A17" font-size="12" font-weight="600">Haar switch {primary_sw}</text>'
        )
    for i in sorted({1, n, *[round(1 + (n - 1) * q / 4) for q in (1, 2, 3)]}):
        parts.append(f'<text x="{x(i):.1f}" y="222" text-anchor="middle" font-size="12">{i}</text>')
    return "".join(parts) + "</svg>"


def _lexical_addon_panel(lex):
    if not lex or not lex.get("mounted"):
        return ""
    rlhf_items = list(lex.get("rlhf_matched_terms", {}).items())[:8]
    eap_items = list(lex.get("eap_matched_phrases", {}).items())[:8]
    rlhf_top_en = ", ".join(f"{k} ({v})" for k, v in rlhf_items) or "none"
    rlhf_top_zh = "、".join(f"{k} ({v})" for k, v in rlhf_items) or "无"
    eap_top_en = ", ".join(f"{k} ({v})" for k, v in eap_items) or "none"
    eap_top_zh = "、".join(f"{k} ({v})" for k, v in eap_items) or "无"

    custom_line = ""
    if lex.get("custom_lexicon_loaded"):
        c_items = list(lex.get("custom_matched_terms", {}).items())[:8]
        c_top_en = ", ".join(f"{k} ({v})" for k, v in c_items) or "none"
        c_top_zh = "、".join(f"{k} ({v})" for k, v in c_items) or "无"
        custom_line = (
            "<p>"
            + bi(
                f"<strong>自定义词袋（{lex['custom_lexicon_size']} 词）：</strong>命中 {lex['custom_hits_count']} 次（{lex['custom_hits_per_1k']:.2f}/千词）— {esc(c_top_zh)}",
                f"<strong>Custom mounted lexicon ({lex['custom_lexicon_size']} terms):</strong> {lex['custom_hits_count']} hits ({lex['custom_hits_per_1k']:.2f}/1k words) — {esc(c_top_en)}",
                raw=True,
            )
            + "</p>"
        )

    sent_links_list = [
        f'<a href="#s{item["sentence_idx"]}">s{item["sentence_idx"]}</a> ({esc("/".join(item["matched_terms"][:3]))})'
        for item in lex.get("flagged_sentences", [])[:15]
    ]
    sent_links_en = ", ".join(sent_links_list) or "None"
    sent_links_zh = "，".join(sent_links_list) or "无"

    quad = lex["diagnostic_quadrant"]
    quad_zh = QUADRANT_LABELS_ZH.get(quad, quad)
    quad_exp_zh = QUADRANT_EXPLANATIONS_ZH.get(quad, lex["quadrant_explanation"])

    return (
        '<aside class="lex"><h3 style="margin-top:0">'
        + bi(
            f"已挂载表层词袋审查 · <code>{esc(quad_zh)}</code>",
            f"Mounted Lexical Bag-of-Words Audit · <code>{esc(quad)}</code>",
            raw=True,
        )
        + "</h3>"
        + f"<p>{bi(quad_exp_zh, lex['quadrant_explanation'])}</p>"
        + "<p>"
        + bi(
            f"<strong>Tier-1 后 2023 RLHF 过剩高频词：</strong>命中 {lex['rlhf_buzz_count']} 次（{lex['rlhf_buzz_per_1k']:.2f}/千词）— {esc(rlhf_top_zh)}<br>"
            f"<strong>Tier-2 学术套话短语库（EAP）：</strong>命中 {lex['eap_template_count']} 次（{lex['eap_template_per_1k']:.2f}/千词）— {esc(eap_top_zh)}",
            f"<strong>Tier-1 Post-2023 RLHF Excess Words:</strong> {lex['rlhf_buzz_count']} hits ({lex['rlhf_buzz_per_1k']:.2f}/1k words) — {esc(rlhf_top_en)}<br>"
            f"<strong>Tier-2 Formulaic EAP / Template Phrases:</strong> {lex['eap_template_count']} hits ({lex['eap_template_per_1k']:.2f}/1k words) — {esc(eap_top_en)}",
            raw=True,
        )
        + "</p>"
        + custom_line
        + "<p><small>"
        + bi(
            f"命中词袋的句子（共 {lex['n_lexical_flagged_sentences']} 句）：{sent_links_zh}",
            f"Flagged lexical sentences ({lex['n_lexical_flagged_sentences']}): {sent_links_en}",
            raw=True,
        )
        + "</small></p></aside>"
    )


def report_html(result, known_source=None, lang="en"):
    initial_lang = lang if lang in SUPPORTED_LANGS else "en"
    doc = result["document_level"]
    loc = result["segment_localization"]
    gen = doc.get("generation_scores") or {}
    lex = doc.get("lexical_addon") or {"mounted": False}
    rhythm, audit = doc["rhythm_profile"], doc["homoglyph_audit"]
    switches = loc["switch_points"]
    engine_mode = result.get("engine_mode", doc.get("engine_mode", "v30"))
    genre_label = gen.get("harmonized_genre") or result.get("genre") or "Empirical_Research"
    genre_zh = GENRE_LABELS["zh"].get(genre_label, genre_label.replace("_", " "))
    genre_en = GENRE_LABELS["en"].get(genre_label, genre_label.replace("_", " "))
    genre_zh_short = genre_zh.split(" (")[0]
    stripped_n = gen.get("boilerplate_sections_stripped", 0)
    splice_alert = bool(doc.get("hybrid_splice_alert"))
    model_name = result.get("model", "HoloCadence-1D v3.0")

    sw_after = (
        (switches.get("haar") or switches.get("hybrid"))["after_sentence"]
        if switches and (switches.get("haar") or switches.get("hybrid"))
        else None
    )

    kpis = [
        (
            bi(f"主引擎判定（{model_name}）", f"Primary verdict ({model_name})"),
            tier_bi(doc["risk_tier"]),
            bi(f'{pct(doc["routed_ai_prob"])} 结构节奏 AI 概率', f'{pct(doc["routed_ai_prob"])} structural probability'),
        ),
        (
            bi("三代模型并行打分", "Tri-generation scores"),
            esc(f'v3.0 {pct(gen.get("v30_holocadence_prob"))}'),
            bi(
                f'混合拼接 {pct(gen.get("v30_hybrid_splice_prob"))} · v2.3 {pct(gen.get("v23_calibrated_prob"))} · v2.2 {pct(gen.get("v22_routed_prob"))}',
                f'Hybrid {pct(gen.get("v30_hybrid_splice_prob"))} · v2.3 {pct(gen.get("v23_calibrated_prob"))} · v2.2 {pct(gen.get("v22_routed_prob"))}',
            ),
        ),
        (
            bi("论文体裁与 C1–C3 清洗", "Genre & C1–C3 hygiene"),
            bi(genre_zh_short, genre_en),
            bi(
                f'已剥离 {stripped_n} 个套话章节 · 句法指纹 z_author：{"可用 (≥24 句)" if gen.get("nyquist_fingerprint_eligible") else "未达阈值 (<24 句)"}',
                f'{stripped_n} boilerplate sections stripped · Nyquist z_author: {"Yes (>=24 sents)" if gen.get("nyquist_fingerprint_eligible") else "No (<24 sents)"}',
            ),
        ),
        (
            bi("Haar 小波混合拼接定位", "Haar wavelet hybrid localizer"),
            bi(
                f"拼接告警 · 第 {sw_after} 句后" if (splice_alert and sw_after) else (f"第 {sw_after} 句后" if sw_after else "—"),
                f"Splice Alert · s{sw_after}" if (splice_alert and sw_after) else (f"After sentence {sw_after}" if sw_after else "—"),
            ),
            bi(
                f'Haar 通量 {num(gen.get("v30_haar_flux"))} · {"检测到局部章节拼接跳变" if splice_alert else "未检测到显著局部拼接跳变"}',
                f'Haar flux {num(gen.get("v30_haar_flux"))} · {"Localized section splice detected" if splice_alert else "No localized splice jump"}',
            ),
        ),
        (
            bi("高风险句子覆盖率", "High-risk sentence coverage"),
            esc(pct(loc["ai_flagged_sentence_rate_1pct"])),
            bi(
                f'{pct(loc["ai_flagged_sentence_rate_5pct"])} 超出 5% 阈值（窗口 {loc["window_sents"]} 句，步长 {loc["stride"]}）',
                f'{pct(loc["ai_flagged_sentence_rate_5pct"])} above 5% cutoff ({loc["window_sents"]}-sent window, stride {loc["stride"]})',
            ),
        ),
        (
            bi("句法节奏与字符伪装审查", "Rhythm & homoglyph guard"),
            bi(f'句长四分位距 {num(rhythm["sent_len_iqr"])} 词', f'IQR {num(rhythm["sent_len_iqr"])}w'),
            bi(
                f'段落落地度 {pct(rhythm["paragraph_dag_sink_grounding"])} · {"发现同形字符伪装告警！" if audit["obfuscation_alert"] else "0 个伪装字符"}',
                f'Sink grounding {pct(rhythm["paragraph_dag_sink_grounding"])} · {"Homoglyph alert!" if audit["obfuscation_alert"] else "0 lookalikes"}',
            ),
        ),
    ]
    cards = "".join(f'<div class="card"><small>{k}</small><strong>{v}</strong><small>{s}</small></div>' for k, v, s in kpis)

    segment_rows = []
    for seg in sorted(loc["segments"], key=lambda s: -s["peak_ai_prob"]):
        segment_rows.append(
            f'<tr><td><a href="#s{seg["sent_start"]}">{seg["sent_start"]}–{seg["sent_end"]}</a></td>'
            f'<td>{esc(", ".join(seg["sections"]))}</td><td>{pct(seg["peak_ai_prob"])}</td><td>{pct(seg["mean_ai_prob"])}</td>'
            f'<td class="{color(seg["risk_tier"])}">{tier_bi(seg["risk_tier"])}</td></tr>'
            f'<tr><td colspan="5"><details><summary>{bi("原文摘录与句法节奏观察", "Excerpt and structural cadence observations")}</summary><p>{esc(seg["excerpt"])}</p>'
            f'<small>{esc(" ".join(seg["structural_drivers"]))}</small></details></td></tr>'
        )
    sec_html = "".join(
        f'<tr><td>{esc(s["section"])}</td><td>{s["n_sents"]}</td><td>{pct(s["routed_ai_prob"])}</td>'
        f'<td class="{color(s["risk_tier"])}">{tier_bi(s["risk_tier"])}</td></tr>'
        for s in loc["section_scores"]
    )

    ig_mode_note = (
        bi(
            "100% 原生 HoloCadence-1D v3.0 开放词类词盲归因：覆盖 12 个纯句法节奏通道 + 3 个子句符号相位（|Σ|=48）。",
            "100% native HoloCadence-1D v3.0 content-lexicon-blind attribution across 12 pure cadence channels + 3 symbolic clause phases (|Σ|=48).",
        )
        if engine_mode != "v22"
        else bi(
            "旧版 ProseShield v2.2 12 通道结构 Logit 归因。",
            "Legacy ProseShield v2.2 12-channel wild structural logit attribution.",
        )
    )
    ig_items = []
    for r in loc["integrated_gradients_top5"]:
        ch = r["dominant_channel"]
        ch_zh = CHANNEL_LABELS_ZH.get(ch, ch)
        exp_zh = CHANNEL_ADVICE_ZH.get(ch, r["explanation"])
        s_idx = r["sentence_idx"]
        mag = r["magnitude"]
        ig_items.append(
            f'<li><a href="#s{s_idx}">{bi(f"第 {s_idx} 句", f"Sentence {s_idx}")}</a> · '
            f'{bi(exp_zh, r["explanation"])} '
            f'({bi(f"主导通道：{ch_zh} ", "")}<code>{esc(ch)}</code>, '
            f'{bi(f"归因幅值 {mag:.3g}", f"magnitude {mag:.3g}")})</li>'
        )
    ig = "".join(ig_items)

    sw_keys = [m for m in ("haar", "hybrid", "cusum", "block") if switches and isinstance(switches.get(m), dict)]
    nms_list = (switches or {}).get("multi_peak_nms") or []
    nms_lines = []
    for pt in nms_list:
        pk_rank = pt["rank"]
        pk_after = pt["after_sentence"]
        pk_score = pt["boundary_score"]
        pk_jump = pt["posterior_jump"]
        nms_lines.append(
            bi(
                f"&bull; 峰值 #{pk_rank}（第 {pk_after} 句后，边界得分 {pk_score:.2f}，&Delta;p {pk_jump:.2f}）：",
                f"&bull; Peak #{pk_rank} after sentence {pk_after} (score {pk_score:.2f}, &Delta;p {pk_jump:.2f}): ",
                raw=True,
            )
            + f'{esc(pt["before_text"])} <b>│</b> {esc(pt["after_text"])}'
        )
    nms_html = (
        "<p><strong>"
        + bi(
            "多峰 NMS 变点估计（Haar 小波 + 后验梯度，&Delta;k &ge; 4 句）：",
            "MULTI-PEAK NMS (Haar + Posterior-Gradient, &Delta;k &ge; 4 sentences):",
            raw=True,
        )
        + "</strong><br>"
        + "<br>".join(nms_lines)
        + "</p>"
        if nms_lines
        else ""
    )

    sw_blocks = []
    for m in sw_keys:
        after_s = switches[m]["after_sentence"]
        sw_blocks.append(
            f'<p><strong>{m.upper()} · {bi(f"第 {after_s} 句之后", f"after sentence {after_s}")}</strong><br>'
            f'{esc(switches[m]["before_text"])} <b>│</b> {esc(switches[m]["after_text"])}</p>'
        )
    contexts = (
        nms_html + "".join(sw_blocks)
        if (sw_blocks or nms_html)
        else bi("有效句子数不足，无法计算变点估计。", "Insufficient length.")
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
                else "Insufficient length / 句数不足"
            )
            reader.append(f'<span id="s{r["sentence_idx"]}" class="{color(r["risk_tier"])}" title="{esc(tip)}">{esc(r["text"])}</span> ')
        reader.append("</p>")

    source = esc(result["source"])
    truth = ""
    if known_source is not None:
        a, b = known_source["ai_sentence_ranges"][0]
        truth = (
            "<aside>"
            + bi(
                f"<strong>已知来源混合稿基准演示：</strong>第 {a}–{b} 句为合成文本；第 {b + 1}–{result['n_sentences']} 句为 LLM 之前的人类 arXiv 论文（真实切换边界在第 {known_source['truth_switch_after']} 句后）。在 1% 阈值下，红色标红覆盖合成段的 {pct(known_source['ai_half_red_coverage'])}，人类段仅覆盖 {pct(known_source['human_half_red_coverage'])}。",
                f"<strong>Known-source hybrid benchmark demonstration.</strong> Sentences {a}–{b} originate from synthetic prose; sentences {b + 1}–{result['n_sentences']} originate from pre-LLM human arXiv prose (true boundary after sentence {known_source['truth_switch_after']}). At the 1% cutoff, red spans cover {pct(known_source['ai_half_red_coverage'])} of the synthetic half and {pct(known_source['human_half_red_coverage'])} of the human half.",
                raw=True,
            )
            + "</aside>"
        )

    lex_badge_zh = (
        "100% 开放词类词盲"
        if not lex.get("mounted")
        else f"已挂载词袋插件：{QUADRANT_LABELS_ZH.get(lex['diagnostic_quadrant'], lex['diagnostic_quadrant']).split(' (')[0]}"
    )
    lex_badge_en = (
        "100% Content-Lexicon Blind"
        if not lex.get("mounted")
        else "Lexical Add-on Mounted: " + lex["diagnostic_quadrant"]
    )

    badges_html = (
        '<div class="badges">'
        f'<span class="badge">HoloCadence-1D v3.0 + ProseShield v2.3 (v{esc(__version__)})</span>'
        f'<span class="badge">{bi(f"引擎：{engine_mode}", f"Engine: {engine_mode}")}</span>'
        f'<span class="badge">{bi(f"体裁：{genre_zh_short}", f"Genre: {genre_label}")}</span>'
        f'<span class="badge {"clean" if not lex.get("mounted") else "alert"}">{bi(lex_badge_zh, lex_badge_en)}</span>'
        + (f'<span class="badge alert">{bi("局部混合拼接告警", "Hybrid Section Splice Alert")}</span>' if splice_alert else "")
        + "</div>"
    )

    no_seg_row = f'<tr><td colspan="5">{bi("未检测到高风险或偏高风险片段。", "No flagged segment.")}</td></tr>'
    no_sent_html = f'<p>{bi("没有可用于分析的有效英文叙述句。", "No eligible narrative sentences.")}</p>'

    return f"""<!doctype html><html lang="{initial_lang}" data-lang="{initial_lang}"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{source} · Paper AI Detector v{esc(__version__)}</title><style>{CSS}</style><header><div>
<div class="topbar"><p>HoloCadence-1D v3.0 + ProseShield v2.3 · {bi(f"科研论文 AI 检测报告 v{__version__}", f"Paper AI Detector v{__version__}")}</p>
<div class="lang-switch" role="group" aria-label="Language"><button type="button" class="lang-btn" data-set-lang="en">English</button><button type="button" class="lang-btn" data-set-lang="zh">中文</button></div></div>
<h1>{source}</h1>{badges_html}<p>{bi(f"共 {result['n_sentences']} 个清洗后英文叙述句 · 学科参考域：{result['discipline']} · 已自动剥离 {stripped_n} 个套话章节", f"{result['n_sentences']} sanitized narrative sentences · {result['discipline']} corridor · {stripped_n} boilerplate sections stripped")}</p>
<nav><a href="#profile">{bi("小波与滑窗概率曲线", "Wavelet & window profile")}</a><a href="#segments">{bi("高风险片段排序", "Flagged segments")}</a><a href="#reader">{bi("原文逐句标注阅读", "Manuscript reader")}</a></nav></div></header>
<main><div class="grid">{cards}</div>{truth}{_lexical_addon_panel(lex)}
<aside>{bi("<strong>科学解读说明：</strong>核心引擎 <code>HoloCadence-1D v3.0</code> 仅基于 48 个词干擦除句法-韵律符号与 12 个纯节奏通道打分（零开放词类实词、零 AI 高频词表）。1% 与 5% 阈值分别对应跨体裁共形校准的 LLM 前假阳性率上限。自动结构初筛结果仅作定量参考，应始终结合领域专家人工评审综合判断。", "<strong>Scientific interpretation.</strong> Core <code>HoloCadence-1D v3.0</code> operates on a 48-symbol stem-erased syntactic-prosodic alphabet and 12 pure cadence channels (zero open-class content words). The 1% and 5% cutoffs control split-conformal pre-LLM false-positive rates across harmonized genres. Automated structural triage should always be paired with domain-expert editorial review.", raw=True)}</aside>
<h2 id="profile">{bi("局部句法节奏与 Haar 变点曲线", "Local cadence & Haar changepoint profile")}</h2><figure><div class="scroll">{chart(loc)}</div>
<figcaption>{bi("横轴为正文句子序号。靛蓝折线表示覆盖该句的滑动窗口峰值结构概率；浅橙底色阴影标记超出 5% 阈值的片段；竖直赭色实线标记 Haar 小波主变点估计，虚线标记多峰 NMS 候选变点。", "Sentence index along the horizontal axis. The indigo curve tracks peak covering-window structural probability; shaded bands mark spans exceeding the 5% cutoff; vertical solid ochre line marks the primary Haar wavelet changepoint estimate, and dashed lines mark multi-peak NMS boundaries.")}</figcaption></figure>
<h2 id="segments">{bi("高风险 / 局部混合拼接片段排序", "Ranked high-AI / hybrid-spliced segments")}</h2><div class="scroll"><table><thead><tr><th>{bi("句子范围", "Sentences")}</th><th>{bi("所属章节", "Sections")}</th><th>{bi("峰值概率", "Peak")}</th><th>{bi("均值概率", "Mean peak")}</th><th>{bi("风险等级", "Tier")}</th></tr></thead>
<tbody>{''.join(segment_rows) or no_seg_row}</tbody></table></div>
<h2>{bi("各章节独立评分", "Independent section scores")}</h2><table><tr><th>{bi("章节名称", "Section")}</th><th>{bi("句数", "Sentences")}</th><th>{bi("结构 AI 概率", "Probability")}</th><th>{bi("风险等级", "Tier")}</th></tr>{sec_html}</table>
<details><summary>{bi("Haar 小波与多峰 NMS 变点位置估计", "Haar wavelet & state changepoint estimates")}</summary>{contexts}</details>
<details><summary>{bi("Top-5 关键句子归因 · 32 步中点积分梯度 (Integrated Gradients)", "Top-5 sentence attributions · 32-step midpoint Integrated Gradients")}</summary><p>{ig_mode_note}</p><ol>{ig}</ol></details>
<h2 id="reader">{bi("原文逐句标注阅读器", "Manuscript reader")}</h2><div class="legend"><span class="tag hi">{bi("超出 1% 误报阈值（高风险）", "Above 1% cutoff")}</span><span class="tag el">{bi("超出 5% 误报阈值（偏高）", "Above 5% cutoff")}</span>
<button type="button" aria-pressed="true" onclick="let a=document.querySelector('article');this.setAttribute('aria-pressed',String(!a.classList.toggle('plain')))">{bi("切换高亮显示", "Toggle highlighting")}</button></div>
<article>{''.join(reader) or no_sent_html}</article></main>
<script>
(function(){{
  const root=document.documentElement;
  function setLang(l){{
    if(l!=='zh'&&l!=='en')return;
    root.setAttribute('data-lang',l);
    root.setAttribute('lang',l);
    document.querySelectorAll('[data-set-lang]').forEach(b=>b.classList.toggle('active',b.getAttribute('data-set-lang')===l));
  }}
  document.querySelectorAll('[data-set-lang]').forEach(b=>b.addEventListener('click',()=>setLang(b.getAttribute('data-set-lang'))));
  window.addEventListener('message',e=>{{if(e.data&&e.data.type==='set-lang')setLang(e.data.lang);}});
  setLang(root.getAttribute('data-lang')||'en');
}})();
</script></html>"""
