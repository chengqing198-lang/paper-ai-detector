"""Optional Mountable Lexical Bag-of-Words Detection Add-on (Off by Default).

Decouples explicit lexical surface markers from HoloCadence-1D v3.0's 100% content-lexicon-blind
1D structural-spectral engine:
  - Tier 1: Post-2023 RLHF Excess Vocabulary Bag (delve, underscore, tapestry, pivotal, nuanced, etc.)
  - Tier 2: Formulaic Academic EAP / Phrasebank Connector & Template Bag
  - Tier 3: User-Supplied Custom Mounted Lexicon (.txt one term/phrase per line, or .json list/dict)
  - 2x2 Structure-vs-Lexicon Diagnostic Quadrant pairing 1D structural risk with surface lexicon density.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

from .cjk_tokenizer import effective_word_count, has_cjk

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

ZH_RLHF_EXCESS_PAT = re.compile(
    r"(?:"
    r"深入(?:探讨|剖析|挖掘|阐释)|至关重要|不可或缺|多维度|全方位|赋能|彰显|凸显|"
    r"错综复杂|相辅相成|有机结合|注入(?:了)?(?:新的|强劲)?活力|"
    r"提供(?:了)?(?:重要|有力|宝贵|坚实)(?:的)?(?:支撑|保障|启示|参考)|"
    r"奠定(?:了)?坚实(?:的)?基础|发挥(?:着|了)?(?:关键|核心|重要|不可替代)(?:的)?作用|"
    r"具有(?:深远|重要|极其重要)(?:的)?(?:意义|价值)|核心抓手|生态闭环"
    r")"
)

ZH_EAP_TEMPLATE_PAT = re.compile(
    r"(?:"
    r"此外|另外|与此同时|不仅如此|值得注意的是|需要指出的是|不可否认的是|"
    r"综上所述|总而言之|总体而言|总的来看|归根结底|换言之|换句话说|"
    r"显而易见|不言而喻|由此可见|一方面[^。！？\n]{1,80}另一方面|"
    r"不仅[^。！？\n]{1,80}(?:而且|更|还)"
    r")"
)

RLHF_EXCESS_PAT = re.compile(
    r"\b(?:"
    r"delve[sd]?|delving|underscore[sd]?|underscoring|multifaceted|pivotal|intricate|"
    r"meticulous(?:ly)?|realm[s]?|tapestr(?:y|ies)|testament|unveil(?:s|ed|ing)?|"
    r"showcas(?:e[sd]?|ing)|nuanced|commendable|interplay|transformative|groundbreaking|"
    r"paramount|revolutioniz(?:e[sd]?|ing)|spearhead(?:s|ed|ing)?|garner(?:s|ed|ing)?|"
    r"bolster(?:s|ed|ing)?|foster(?:s|ed|ing)?|harness(?:es|ed|ing)?|leverag(?:e[sd]?|ing)"
    r")\b",
    re.I,
)

EAP_TEMPLATE_PAT = re.compile(
    r"\b(?:"
    r"moreover|furthermore|additionally|nevertheless|nonetheless|consequently|subsequently|"
    r"in addition|on the other hand|it is worth noting(?: that)?|"
    r"plays? a (?:vital|crucial|key|pivotal|important) role|"
    r"great attention has been paid|to the best of our knowledge|"
    r"overall,\s+these (?:findings|results)|in summary,\s+our (?:findings|results)"
    r")\b",
    re.I,
)

QUADRANT_DESCRIPTIONS = {
    "OVERT_UNSCRUBBED_AI_PATTERN": (
        "Both 1D structural cadence and mounted RLHF excess vocabulary are elevated, "
        "characteristic of unedited generative prose."
    ),
    "STEALTH_LEXICON_SCRUBBED_AI_PATTERN": (
        "1D structural cadence is elevated despite zero/low RLHF marker words, "
        "characteristic of buzzword-scrubbed or prompt-constrained generative prose."
    ),
    "FORMULAIC_PHRASEBANK_HUMAN_PATTERN": (
        "1D structural cadence remains within the pre-LLM human corridor despite surface EAP/marker words, "
        "protecting formulaic or non-Anglophone academic phrasebank usage from lexical false positives."
    ),
    "HUMAN_CONSISTENT_BOTH": (
        "Both 1D structural cadence and mounted lexical bag densities fall within pre-LLM human baselines."
    ),
}


def load_custom_lexicon(custom_lexicon_path: str | Path) -> list[tuple[str, re.Pattern]]:
    """Load custom terms/phrases from a .txt (one per line) or .json (list or dict) file."""
    path = Path(custom_lexicon_path).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"Custom lexicon file not found: {path}")

    raw_terms: list[str] = []
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(data, list):
            raw_terms = [str(x).strip() for x in data if str(x).strip()]
        elif isinstance(data, dict):
            items = data.get("terms") if isinstance(data.get("terms"), list) else list(data.keys())
            raw_terms = [str(x).strip() for x in items if str(x).strip()]
        else:
            raise ValueError("Custom JSON lexicon must be a JSON array of strings or an object.")
    else:
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            s = line.strip()
            if s and not s.startswith("#"):
                raw_terms.append(s)

    seen: set[str] = set()
    compiled: list[tuple[str, re.Pattern]] = []
    for term in raw_terms:
        key = " ".join(term.split()).lower()
        if not key or key in seen:
            continue
        seen.add(key)
        escaped = r"\s+".join(re.escape(part) for part in key.split())
        if key[0].isascii() and key[0].isalnum() and key[-1].isascii() and key[-1].isalnum():
            pat = re.compile(rf"\b{escaped}\b", re.I)
        else:
            pat = re.compile(escaped, re.I)
        compiled.append((key, pat))
    return compiled


def evaluate_lexical_addon(
    rows: list,
    structural_risk_tier: str,
    enabled: bool = False,
    custom_lexicon_path: str = "",
) -> dict:
    """Run optional bag-of-words lexical scan when mounted; return {'mounted': False} when unmounted."""
    has_custom = bool(custom_lexicon_path and str(custom_lexicon_path).strip())
    if not enabled and not has_custom:
        return {"mounted": False}

    custom_patterns = load_custom_lexicon(custom_lexicon_path) if has_custom else []
    rlhf_counter: Counter[str] = Counter()
    eap_counter: Counter[str] = Counter()
    custom_counter: Counter[str] = Counter()
    flagged_sentences: list[dict] = []
    total_words = 0

    use_cjk = any(has_cjk(row.text or "") for row in rows)
    for row in rows:
        text = row.text or ""
        total_words += effective_word_count(text) if use_cjk else len(WORD_RE.findall(text))
        r_hits = [m.group(0).lower() for m in RLHF_EXCESS_PAT.finditer(text)]
        e_hits = [" ".join(m.group(0).lower().split()) for m in EAP_TEMPLATE_PAT.finditer(text)]
        if use_cjk:
            r_hits.extend(m.group(0) for m in ZH_RLHF_EXCESS_PAT.finditer(text))
            e_hits.extend(m.group(0) for m in ZH_EAP_TEMPLATE_PAT.finditer(text))
        c_hits: list[str] = []
        for c_term, c_pat in custom_patterns:
            found = c_pat.findall(text)
            if found:
                c_hits.extend([c_term] * len(found))

        rlhf_counter.update(r_hits)
        eap_counter.update(e_hits)
        custom_counter.update(c_hits)

        if r_hits or e_hits or c_hits:
            combined = list(dict.fromkeys([*r_hits, *c_hits, *e_hits]))
            flagged_sentences.append({
                "sentence_idx": row.sentence_idx,
                "section": row.section,
                "rlhf_terms": list(dict.fromkeys(r_hits)),
                "eap_phrases": list(dict.fromkeys(e_hits)),
                "custom_terms": list(dict.fromkeys(c_hits)),
                "matched_terms": combined,
            })

    denom = max(total_words, 1)
    rlhf_total = int(sum(rlhf_counter.values()))
    eap_total = int(sum(eap_counter.values()))
    custom_total = int(sum(custom_counter.values()))

    rlhf_per_1k = round(1000.0 * rlhf_total / denom, 4)
    eap_per_1k = round(1000.0 * eap_total / denom, 4)
    custom_per_1k = round(1000.0 * custom_total / denom, 4)

    structure_flagged = structural_risk_tier in ("HIGH_RISK_1PCT", "ELEVATED_RISK_5PCT")
    rlhf_elevated = rlhf_total >= 2 or rlhf_per_1k >= 1.5 or custom_total >= 2
    eap_elevated = eap_total >= 3 or eap_per_1k >= 3.0

    if structure_flagged and rlhf_elevated:
        quadrant = "OVERT_UNSCRUBBED_AI_PATTERN"
    elif structure_flagged and not rlhf_elevated:
        quadrant = "STEALTH_LEXICON_SCRUBBED_AI_PATTERN"
    elif (not structure_flagged) and (rlhf_elevated or eap_elevated):
        quadrant = "FORMULAIC_PHRASEBANK_HUMAN_PATTERN"
    else:
        quadrant = "HUMAN_CONSISTENT_BOTH"

    return {
        "mounted": True,
        "total_words_scanned": total_words,
        "rlhf_buzz_count": rlhf_total,
        "rlhf_buzz_per_1k": rlhf_per_1k,
        "rlhf_matched_terms": dict(rlhf_counter.most_common(25)),
        "eap_template_count": eap_total,
        "eap_template_per_1k": eap_per_1k,
        "eap_matched_phrases": dict(eap_counter.most_common(25)),
        "custom_lexicon_loaded": has_custom,
        "custom_lexicon_size": len(custom_patterns),
        "custom_hits_count": custom_total,
        "custom_hits_per_1k": custom_per_1k,
        "custom_matched_terms": dict(custom_counter.most_common(25)),
        "n_lexical_flagged_sentences": len(flagged_sentences),
        "flagged_sentences": flagged_sentences[:50],
        "diagnostic_quadrant": quadrant,
        "quadrant_explanation": QUADRANT_DESCRIPTIONS[quadrant],
    }
