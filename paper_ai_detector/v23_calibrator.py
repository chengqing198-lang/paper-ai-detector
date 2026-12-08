"""Zero-pickle, zero-sklearn ProseShield v2.3 Genre-Calibrated Residual GBDT & C1-C3 Hygiene Engine."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

import numpy as np

from .cjk_tokenizer import ZH_CITATION_PAREN_RE, effective_word_count, has_cjk
from .ingest import Manuscript, Section
from artifacts.prose_shield import rhythm_features as rf

HARMONIZED_GENRES = (
    "Empirical_Research",
    "Review_Survey",
    "ClinicalTrial_MetaAnalysis",
    "BriefLetter_Communication",
    "Perspective_Thematic",
)
GENRE_CHOICES = ("auto", *HARMONIZED_GENRES)

COMPOUND_PREFIXES = frozenset({
    "non", "pre", "post", "anti", "semi", "multi", "inter", "intra", "cross", "self",
    "co", "sub", "super", "ultra", "micro", "macro", "nano", "quasi", "pseudo", "meta",
    "over", "under", "high", "low", "well", "long", "short", "single", "double", "two", "three",
})

HYPHEN_WRAP_RE = re.compile(r"\b([A-Za-z]{3,})-\s+([a-z]{3,})\b")

# C1: Non-narrative back-matter / publisher boilerplate / AI disclosure section headings
BOILERPLATE_SEC_RE = re.compile(
    r"^\s*(?:(?:s|sec(?:tion)?)?\s*\d+(?:\.\d+)*[.:)]?\s*)?(?:"
    r"declarations?|availability of data|data (?:and (?:code|materials?|software) )?availability|"
    r"code (?:and data )?availability|sample availability|institutional review board|"
    r"informed consent|ethics?(?: approval| statement| declarations?)?|animal ethics|"
    r"consent (?:for publication|to participate)|competing interests?|conflicts? of interest|"
    r"disclosure(?: statement| of potential conflicts)?|funding(?: information| statement)?|"
    r"financial support|role of the funding source|acknowledg(?:e)?ments?|"
    r"authors?'?\s*contributions?|contributions?|credit authorship contribution|"
    r"abbreviations?|list of abbreviations|nomenclature|glossary|"
    r"supplementary (?:information|materials?|data|tables?|figures?)|supporting information|"
    r"additional files?|electronic supplementary material|publisher'?s? note|"
    r"open access|rights and permissions|footnotes?|notes?|references?|bibliography|"
    r"appendix|appendices|highlights|graphical abstract|key\s*points|"
    r"致谢|鸣谢|参考文献|引用文献|利益冲突(?:声明)?|作者贡献(?:声明)?|数据(?:与代码)?可用性(?:声明)?|"
    r"代码可用性(?:声明)?|基金资助|资助信息|伦理(?:审批|声明)|附录|补充材料"
    r")\s*[:.：]?\s*$",
    re.I,
)

AI_DISCLOSURE_SEC_RE = re.compile(
    r"declaration of generative ai|ai-assisted technologies|use of (?:large language|generative ai|artificial intelligence|llm)|"
    r"生成式人工智能(?:使用)?声明|AI\s*辅助(?:写作|技术)(?:使用)?声明|人工智能(?:辅助)?使用声明",
    re.I,
)

BOILERPLATE_PARA_START_RE = re.compile(
    r"^(?:"
    r"this (?:work|study|research|project) was (?:supported|funded|financed) by|"
    r"funding\s*:|acknowledg(?:e)?ments?\s*:|competing interests?\s*:|conflicts? of interest\s*:|"
    r"the authors declare (?:that they have )?no (?:competing|conflict|known competing)|"
    r"data availability\s*:|code availability\s*:|availability of data and materials\s*:|"
    r"all data (?:generated|analyzed|supporting)|"
    r"the datasets? (?:used|generated|analyzed) during the current study|"
    r"author contributions?\s*:|credit authorship contribution statement\s*:|conceptualization\s*,\s*[A-Z]\.|"
    r"ethics approval(?: and consent to participate)?\s*:|informed consent was obtained from all|"
    r"institutional review board statement\s*:|trial registration\s*:|"
    r"declaration of generative ai(?: and ai-assisted technologies)?\s*:|"
    r"during the preparation of this work\s*,?\s*the authors? used|"
    r"(?:©|copyright\s*(?:©|\(c\))?\s*(?:19|20)\d{2})|all rights reserved\.?|"
    r"this is an open access article distributed under the terms of"
    r")",
    re.I,
)

# C2: LaTeX/MathML double-render noise, URLs/DOIs, and Harvard + Vancouver citation equalization
LATEX_NOISE_RE = re.compile(
    r"\\documentclass(?:\[[^\]]*\])?\{[^}]*\}|"
    r"\\usepackage(?:\[[^\]]*\])?\{[^}]*\}|"
    r"\\setlength\{[^}]*\}\{[^}]*\}|"
    r"\\(?:oddsidemargin|evensidemargin|textwidth|topmargin|headheight|headsep|parindent|parskip)\b[^\s]*|"
    r"\\begin\{(?:document|equation\*?|align\*?|gather\*?|math|displaymath|array|matrix|pmatrix|bmatrix|tabular)\}"
    r".*?\\end\{(?:document|equation\*?|align\*?|gather\*?|math|displaymath|array|matrix|pmatrix|bmatrix|tabular)\}|"
    r"\\(?:frac|sqrt|sum|prod|int|mathcal|mathbb|mathbf|mathrm|mathit|mathsf|operatorname|left|right|"
    r"cdot|times|pm|leq|geq|neq|approx|sim|infty|partial|nabla|alpha|beta|gamma|delta|epsilon|varepsilon|"
    r"zeta|eta|theta|iota|kappa|lambda|mu|nu|xi|pi|rho|sigma|tau|upsilon|phi|varphi|chi|psi|omega)\b(?:\{[^{}]*\})*",
    re.S,
)
URL_DOI_RE = re.compile(r"https?://\S+|www\.\S+|\b(?:doi\s*:\s*)?10\.\d{4,9}/[-._;()/:A-Za-z0-9]+\b", re.I)

CITATION_PAREN_RE = re.compile(
    r"\(\s*(?:(?:e\.g\.|i\.e\.|see|cf\.)\s*,?\s*)?"
    r"[A-Z][A-Za-z'`-]+(?:\s+(?:et\s+al\.?|(?:and|&)\s+[A-Z][A-Za-z'`-]+))?"
    r"\s*,?\s*(?:19|20)\d{2}[a-z]?(?:\s*,\s*(?:19|20)\d{2}[a-z]?)*"
    r"(?:\s*;\s*[A-Z][A-Za-z'`-]+(?:\s+(?:et\s+al\.?|(?:and|&)\s+[A-Z][A-Za-z'`-]+))?"
    r"\s*,?\s*(?:19|20)\d{2}[a-z]?(?:\s*,\s*(?:19|20)\d{2}[a-z]?)*)*\s*\)"
)
CITATION_BRACKET_RE = re.compile(r"\[\s*\d{1,3}(?:\s*[,–—-]\s*\d{1,3})*\s*\]")

STRUCT_ABS_LABEL_RE = re.compile(
    r"(?:^|(?<=[.!?]\s))(?:"
    r"BACKGROUND(?:\s+AND\s+(?:AIMS?|OBJECTIVES?))?|OBJECTIVES?|AIMS?|PURPOSE|RATIONALE|"
    r"DESIGN(?:,\s*SETTING,\s*AND\s*PARTICIPANTS)?|SETTING|PARTICIPANTS|PATIENTS(?:\s+AND\s+METHODS)?|"
    r"MATERIALS?\s+AND\s+METHODS?|INTERVENTIONS?|EXPOSURES?|"
    r"METHODS?(?:\s+AND\s+(?:MATERIALS|FINDINGS|ANALYSIS))?|"
    r"MAIN\s+OUTCOMES?(?:\s+AND\s+MEASURES)?|MEASUREMENTS?(?:\s+AND\s+MAIN\s+RESULTS)?|"
    r"RESULTS?|FINDINGS?|INTERPRETATION|LIMITATIONS?|"
    r"CONCLUSIONS?(?:\s+AND\s+RELEVANCE)?|SIGNIFICANCE|IMPORTANCE|IMPLICATIONS"
    r")\s*:\s+",
    re.I,
)
ABSTRACT_TAIL_NOISE_RE = re.compile(
    r"(?:\s*(?:©|\(c\)|copyright)\s*(?:19|20)\d{2}[^.]{0,140}\.?$|"
    r"\s*this article is protected by copyright\.?\s*all rights reserved\.?$|"
    r"\s*(?:clinical\s*)?trial\s*registration\s*:.*$)",
    re.I,
)

WORD_PAT = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
EAP_POLISH_PAT = re.compile(
    r"\b(?:moreover|furthermore|nevertheless|nonetheless|consequently|subsequently|"
    r"in addition|on the other hand|it is worth noting|plays? a (?:vital|crucial|key|important) role|"
    r"great attention has been paid|to the best of our knowledge)\b",
    re.I,
)


def _join_hyphen_wrap(match: re.Match) -> str:
    left, right = match.group(1), match.group(2)
    if left.lower() in COMPOUND_PREFIXES:
        return f"{left}-{right}"
    return f"{left}{right}"


def sanitize_prose_paragraph(raw: str, is_abstract: bool = False) -> tuple[str, int, int]:
    """C2 sanitization: PDF line-wrap de-hyphenation, LaTeX/URL scrubbing, and Harvard/Vancouver citation equalization."""
    txt = raw or ""
    txt, n_hyph = HYPHEN_WRAP_RE.subn(_join_hyphen_wrap, txt)
    txt, _ = LATEX_NOISE_RE.subn(" ", txt)
    txt = URL_DOI_RE.sub(" ", txt)
    txt, n_c1 = CITATION_PAREN_RE.subn("", txt)
    txt, n_c2 = CITATION_BRACKET_RE.subn("", txt)
    n_czh = 0
    if has_cjk(txt):
        txt, n_czh = ZH_CITATION_PAREN_RE.subn("", txt)
    if is_abstract:
        txt = STRUCT_ABS_LABEL_RE.sub("", txt)
        txt = ABSTRACT_TAIL_NOISE_RE.sub("", txt)
    txt = re.sub(r"\s+([,.;:?!])", r"\1", txt)
    txt = re.sub(r"\s+", " ", txt).strip()
    return txt, n_hyph, (n_c1 + n_c2 + n_czh)


def classify_section_role_v23(title: str, sec_position_idx: int, saw_body_opening: bool) -> str:
    """Chronology-preserving section classifier preventing thematic headings from collapsing into Introduction."""
    t = (title or "").lower().strip()
    if re.search(r"\b(?:abstract|summary)\b", t):
        return "Abstract"
    if re.search(
        r"\b(?:method|methodology|material|experimental|study design|data and|identification|empirical strategy|"
        r"problem formulation|model architecture|proposed method|protocol|statistical analysis|preliminar)\b",
        t,
    ):
        return "Methods"
    if re.search(r"\b(?:conclu|closing|outlook|future work|summary and)\b", t):
        return "Conclusion"
    if re.search(r"\b(?:discussion|implication|policy|limitation)\b", t):
        return "Discussion"
    if re.search(r"\b(?:intro|background|motivation|related work|literature review)\b", t):
        return "Introduction" if sec_position_idx <= 2 else "Results"
    if re.search(r"\b(?:result|finding|evaluation|ablation|case study|application|analysis|experiment)\b", t):
        return "Results"
    if not saw_body_opening:
        return "Introduction"
    return "Results"


def detect_harmonized_genre(title: str, section_names: list[str], total_words: int, requested_genre: str = "auto") -> str:
    """C3 multi-signal genre harmonizer across the 5 canonical genres."""
    if requested_genre and requested_genre != "auto":
        if requested_genre not in HARMONIZED_GENRES:
            raise ValueError(f"Unknown genre: {requested_genre}")
        return requested_genre

    t_low = (title or "").lower()
    sec_low = [s.lower() for s in section_names]
    joined_sec = " | ".join(sec_low)
    blob = f"{t_low} || {joined_sec}"

    has_methods = any(
        re.search(r"(?:\b(?:methods?|materials?|methodology|experimental|study design|data and|empirical strategy|protocol)\b|研究方法|材料与方法|数据与方法|实验方法|实验设计|识别策略|模型设计)", s)
        for s in sec_low
    )
    has_results = any(
        re.search(r"(?:\b(?:results?|findings?|empirical results|experiments?|evaluation)\b|实验结果|实证结果|研究结果|结果与分析|消融实验)", s)
        for s in sec_low
    )

    if re.search(r"(?:\b(?:meta-analysis|systematic review|randomized controlled trial|randomised controlled trial|clinical trial|prisma|consort)\b|荟萃分析|元分析|系统综述|随机对照试验|临床试验)", blob):
        return "ClinicalTrial_MetaAnalysis"
    if re.search(r"(?:\b(?:a review|comprehensive review|critical review|literature review|scoping review|narrative review|state of the art|recent advances in|overview of|survey of)\b|研究综述|文献综述|进展综述|研究进展)", t_low):
        return "Review_Survey"
    if re.search(r"(?:\b(?:perspective|commentary|editorial|opinion|viewpoint|roadmap)\b|述评|评述|观点|展望|评论)", t_low) and not has_results:
        return "Perspective_Thematic"
    if has_methods and has_results:
        return "Empirical_Research"
    if total_words < 1350:
        return "BriefLetter_Communication"
    if not has_methods and not has_results and total_words >= 3200 and any(re.search(r"(?:\b(?:review|survey|overview)\b|综述|进展)", s) for s in sec_low):
        return "Review_Survey"
    if not has_methods and not has_results and total_words >= 2400:
        return "Perspective_Thematic"
    return "Empirical_Research"


def resolve_macro_discipline(discipline: str, title: str, text_sample: str) -> str:
    """Map 6-domain ProseShield corridor to the 10 verified v2.3 macro-disciplines."""
    if discipline == "EcoEnv":
        return "EcoEnv"
    if discipline == "EarthHydro":
        return "EarthHydro"
    if discipline == "CompAI":
        return "CompAI"
    probe = f"{title} {text_sample[:1500]}".lower()
    if discipline == "BioMed":
        if re.search(r"\b(?:patient|clinical|hospital|randomized|cohort|trial|oncolog|carcinoma|mortality|surgery|therapy|diagnosis|epidemiolog)\b", probe):
            return "BioMed_Clinical"
        return "BioMed_Basic"
    if discipline == "PhysEng":
        if re.search(r"\b(?:catalys|perovskite|battery|electrocatal|polymer|nanomaterial|synthesis|crystal|electrochem|photocatal|chemical|chemistry|molecules)\b", probe):
            return "ChemMater"
        if re.search(r"\b(?:theorem|markov|asymptotic|stochastic|bayesian|differential equation|banach|hilbert|topology|combinator|mathematical|lemma|corollary)\b", probe):
            return "MathStat"
        return "PhysEng"
    if discipline == "EconSoc":
        if re.search(r"\b(?:psycholog|sociolog|education|history|historic|linguistic|philosophy|social science|humanit|mental health|behavior|cognitive|urban)\b", probe):
            return "HumSocPsych"
        return "EconMgmt"
    return "CompAI"


def sanitize_manuscript_c1_c3(paper: Manuscript, requested_genre: str = "auto") -> tuple[Manuscript, dict]:
    """Apply C1-C3 boilerplate stripping, PDF de-hyphenation, and Harvard/Vancouver citation equalization."""
    stripped_sections = 0
    citations_equalized = 0
    dehyphenated_words = 0

    clean_sections: list[Section] = []
    kept_sec_names: list[str] = []

    for sec in paper.sections:
        sname = (sec.name or "").strip()
        sname_clean = re.sub(r"^#+\s*", "", sname).strip()
        if AI_DISCLOSURE_SEC_RE.search(sname_clean) or BOILERPLATE_SEC_RE.search(sname_clean):
            stripped_sections += 1
            continue
        is_abs = bool(re.search(r"\b(?:abstract|summary)\b", sname_clean, re.I))
        clean_paras: list[str] = []
        for para in sec.paragraphs:
            if not para or not para.strip():
                continue
            p_head = para.strip()[:180]
            if AI_DISCLOSURE_SEC_RE.search(p_head) or BOILERPLATE_PARA_START_RE.search(para.strip()):
                stripped_sections += 1
                continue
            cp, n_hyph, n_cit = sanitize_prose_paragraph(para, is_abstract=is_abs)
            dehyphenated_words += n_hyph
            citations_equalized += n_cit
            if cp:
                clean_paras.append(cp)
        if clean_paras:
            clean_sections.append(Section(sname, clean_paras))
            kept_sec_names.append(sname)

    total_words = sum(
        effective_word_count(p) if has_cjk(p) else len(p.split())
        for s in clean_sections
        for p in s.paragraphs
    )
    harmonized_genre = detect_harmonized_genre(paper.name, kept_sec_names, total_words, requested_genre=requested_genre)
    cleaned_ms = Manuscript(paper.name, clean_sections, table_count=paper.table_count)
    hygiene_meta = {
        "harmonized_genre": harmonized_genre,
        "boilerplate_sections_stripped": stripped_sections,
        "citations_equalized": citations_equalized,
        "dehyphenated_words": dehyphenated_words,
        "clean_words": total_words,
    }
    return cleaned_ms, hygiene_meta


class V23Calibrator:
    """Pure-NumPy/Python HistGradientBoosting JSON tree evaluator & 100k genre-residual scorer."""

    def __init__(self, json_path: Path) -> None:
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        self.version: str = payload.get("version", "ProseShield_v2.3_100k")
        self.feature_cols: list[str] = list(payload["feature_cols"])
        self.baseline_prediction: float = float(payload["baseline_prediction"])
        self.trees: list[dict] = payload["trees"]
        self.baseline_tables: dict = payload["baseline_tables"]
        self.genre_conformal_thresholds: dict = payload["genre_conformal_thresholds"]

    def thresholds(self, genre: str) -> tuple[float, float]:
        g_cfg = self.genre_conformal_thresholds.get(genre) or self.genre_conformal_thresholds.get("Empirical_Research")
        return float(g_cfg["threshold_1pct"]), float(g_cfg["threshold_5pct"])

    def predict_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        """Evaluate all 250 exported GBDT trees in pure NumPy/Python with <1e-15 parity to sklearn."""
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        n_rows = arr.shape[0]
        raw = np.full(n_rows, self.baseline_prediction, dtype=np.float64)
        for tr in self.trees:
            is_leaf = tr["is_leaf"]
            f_idx = tr["feature_idx"]
            thr = tr["num_threshold"]
            left = tr["left"]
            right = tr["right"]
            val = tr["value"]
            m_left = tr["missing_go_to_left"]
            for i in range(n_rows):
                node = 0
                row = arr[i]
                while not is_leaf[node]:
                    xv = float(row[f_idx[node]])
                    if math.isnan(xv):
                        node = left[node] if m_left[node] else right[node]
                    elif xv <= thr[node]:
                        node = left[node]
                    else:
                        node = right[node]
                raw[i] += val[node]
        return 1.0 / (1.0 + np.exp(-raw))

    def score_cleaned(
        self,
        cleaned_ms: Manuscript,
        discipline: str,
        harmonized_genre: str,
        detector,
        paragraph_metrics_fn,
    ) -> dict | None:
        """Compute exact 25-feature ProseShield v2.3 genre×discipline residual probability on a C1-C3 sanitized Manuscript."""
        if any(has_cjk(p) for sec in cleaned_ms.sections for p in sec.paragraphs):
            return None
        v23_secs: list[tuple[str, list[str]]] = []
        saw_open = False
        all_sents_ordered = []
        full_text_chunks: list[str] = []
        has_methods = 0
        has_results = 0

        for idx, sec in enumerate(cleaned_ms.sections):
            cps = [p for p in sec.paragraphs if p]
            if not cps:
                continue
            full_text_chunks.extend(cps)
            crole = classify_section_role_v23(sec.name, idx, saw_open)
            if crole != "Abstract":
                saw_open = True
            v23_secs.append((crole, cps))
            sec_sent_cnt = 0
            for p in cps:
                for s in rf.split_sentences(p):
                    d_obj = rf.describe(s)
                    sec_sent_cnt += 1
                    all_sents_ordered.append((crole, d_obj.words, d_obj))
            if sec_sent_cnt >= 4:
                if crole == "Methods":
                    has_methods = 1
                elif crole == "Results":
                    has_results = 1

        if len(all_sents_ordered) < 4:
            return None

        ms23 = Manuscript(
            cleaned_ms.name,
            [Section(cr, cps) for cr, cps in v23_secs],
            table_count=cleaned_ms.table_count,
        )
        f23 = rf.extract(ms23.schema(discipline))
        if f23.metrics["n_narrative_sentences"] < 4:
            return None

        doc23 = detector.score(f23)
        groups23 = ms23.groups()
        rows23 = [r for _, g in groups23 for r in g]
        descs23 = [rf.describe(r.text) for r in rows23]
        rhy23 = paragraph_metrics_fn(rows23, descs23)

        # Evaluate 16-sentence min_reliable windows for fixed16_prob_mean, fixed16_prob_p90, and qrole_max
        n_rows = len(rows23)
        w_fix = min(16, n_rows)
        starts = list(range(0, n_rows - w_fix + 1, 4))
        if starts[-1] != n_rows - w_fix:
            starts.append(n_rows - w_fix)
        win23_probs = [float(detector.window_score(rows23[st : st + w_fix], descs23[st : st + w_fix], discipline)) for st in starts]

        n_tot_s = len(all_sents_ordered)
        qrole_max: dict[str, float] = {}
        if win23_probs and n_tot_s >= 16:
            for st, wp in zip(starts, win23_probs):
                s0 = st
                s1_1 = st + w_fix
                mid_u = min(0.9999, max(0.0, 0.5 * (s0 + s1_1) / n_tot_s))
                vi = int(mid_u * 20)
                drole = all_sents_ordered[min(n_tot_s - 1, (s0 + s1_1) // 2)][0]
                qk = f"{drole}_{vi // 5}"
                if wp > qrole_max.get(qk, -1.0):
                    qrole_max[qk] = round(wp, 5)

        blob = " ".join(full_text_chunks)
        nw = max(len(WORD_PAT.findall(blob)), 1)
        eap_hits = len(EAP_POLISH_PAT.findall(blob))
        all_w = np.array([x[1] for x in all_sents_ordered], dtype=float)
        cv_w = float(np.std(all_w) / max(np.mean(all_w), 1e-6))
        short16 = float(np.mean(all_w <= 16))
        med20_32 = float(np.mean((all_w >= 20) & (all_w <= 32)))
        iqr_w = float(np.subtract(*np.percentile(all_w, [75, 25])))
        alt_idx = float(np.mean(np.abs(np.diff(all_w)) / np.maximum(all_w[1:] + all_w[:-1], 1.0))) if len(all_w) >= 2 else 0.0
        nom_rate = 100.0 * sum(x[2].nominal for x in all_sents_ordered) / nw
        num_rate = float(np.mean([x[2].clusters for x in all_sents_ordered]))
        chain_gt3 = float(np.mean([x[2].chain > 3 for x in all_sents_ordered]))

        fixed16_iqr_med = None
        fixed16_med20_32 = None
        if len(all_w) >= 16:
            w16_iqrs = []
            w16_m20s = []
            st16_list = list(range(0, len(all_w) - 16 + 1, 8))
            if st16_list[-1] != len(all_w) - 16:
                st16_list.append(len(all_w) - 16)
            for st16 in st16_list:
                seg16 = np.sort(all_w[st16 : st16 + 16])
                w16_iqrs.append(float(0.5 * (seg16[11] + seg16[12]) - 0.5 * (seg16[3] + seg16[4])))
                w16_m20s.append(float(np.mean((seg16 >= 20) & (seg16 <= 32))))
            fixed16_iqr_med = round(float(np.median(w16_iqrs)), 3)
            fixed16_med20_32 = round(float(np.mean(w16_m20s)), 4)

        mdisc = resolve_macro_discipline(discipline, cleaned_ms.name, blob)
        lb = doc23["length_bin"]
        p_back = round(float(doc23["routed_ai_prob"]), 6)

        bt = self.baseline_tables
        md, sd = (
            bt["doc_fine"].get(f"{harmonized_genre}__{mdisc}__{lb}")
            or bt["doc_mid"].get(f"{harmonized_genre}__{lb}")
            or bt["doc_coarse"].get(lb, [0.15, 0.10])
        )
        base_exp = round(float(md), 5)
        base_res = round((p_back - float(md)) / float(sd), 5)

        zs = []
        for qk, wp in qrole_max.items():
            mw, sw = (
                bt["win_fine"].get(f"{harmonized_genre}__{mdisc}__{qk}")
                or bt["win_mid"].get(f"{harmonized_genre}__{qk}", [0.45, 0.15])
            )
            zs.append((wp - float(mw)) / float(sw))
        max_win_z = round(max(zs), 5) if zs else base_res

        feat_map = {
            "v23_backbone_prob": p_back,
            "v23_wild_prob": round(float(doc23.get("dual_scale_wild_prob") or p_back), 6),
            "v23_stack_prob": round(float(doc23.get("dual_scale_stack_prob") or p_back), 6),
            "sent_len_mean": round(float(np.mean(all_w)), 3),
            "sent_len_cv": round(cv_w, 4),
            "sent_len_iqr": round(iqr_w, 3),
            "fixed16_iqr_eff": fixed16_iqr_med if fixed16_iqr_med is not None else round(iqr_w, 3),
            "fixed16_med20_32_eff": fixed16_med20_32 if fixed16_med20_32 is not None else round(med20_32, 4),
            "fixed16_prob_mean": round(float(np.mean(win23_probs)), 5) if win23_probs else round(p_back, 5),
            "fixed16_prob_p90": round(float(np.percentile(win23_probs, 90)), 5) if win23_probs else round(p_back, 5),
            "short_le16_share": round(short16, 4),
            "medium_20_32_share": round(med20_32, 4),
            "local_alt_index": round(alt_idx, 4),
            "monotone_run3_rate": round(float(rhy23.get("monotone_run3_rate") or 0.0), 4),
            "dag_sink_grounding": round(float(rhy23.get("paragraph_dag_sink_grounding") or 0.0), 4),
            "hollow_ending_rate": round(float(rhy23.get("hollow_ending_rate") or 0.0), 4),
            "nominal_rate": round(nom_rate, 4),
            "num_cluster_per_sent": round(num_rate, 4),
            "noun_chain_gt3_share": round(chain_gt3, 4),
            "eap_per_1k": round(1000.0 * eap_hits / nw, 4),
            "has_methods_sec": has_methods,
            "has_results_sec": has_results,
            "baseline_expected_prob": base_exp,
            "baseline_residual_prob": base_res,
            "max_win_residual_z": max_win_z,
        }
        x_vec = np.asarray([[float(feat_map[col]) for col in self.feature_cols]], dtype=np.float32)
        v23_prob = float(self.predict_proba_matrix(x_vec)[0])
        high_1pct, elev_5pct = self.thresholds(harmonized_genre)
        return {
            "v23_calibrated_prob": v23_prob,
            "v23_backbone_prob": p_back,
            "threshold_1pct_fpr": high_1pct,
            "threshold_5pct_fpr": elev_5pct,
            "macro_discipline": mdisc,
            "baseline_expected_prob": base_exp,
            "baseline_residual_z": base_res,
            "max_win_residual_z": max_win_z,
            "ms23": ms23,
            "doc23_backbone": doc23,
            "features_23": f23,
            "rhythm_23": {
                **rhy23,
                "sent_len_iqr": float(f23.metrics["sent_len_iqr"]),
                "medium_20_32_share": float(f23.metrics["mid_bloat_20_32_share"]),
            },
        }
