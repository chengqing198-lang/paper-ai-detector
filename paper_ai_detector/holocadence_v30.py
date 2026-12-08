"""HoloCadence-1D Lexicon-Blind Symbolic-Spectral & Multi-Peak Haar Wavelet Hybrid Localizer.

100% Open-Class Content-Lexicon Blind:
  - Zero open-class content nouns, verbs, adjectives, or buzzword bags.
  - |Sigma| = 48 stem-erased syntactic-prosodic token vocabulary + 12 pure syntactic/cadence scalar channels.
  - Multi-scale intra-sentence CNN (k=3, 5) with 3 symbolic clause phases (opening, body, tail closure) -> 36-D sentence state.
  - 3-stage dilated residual 1D TCN (dilations 1, 2, 4) across W = 48 sentence horizon.
  - Spectral-wavelet manifold head: mean(48) + std(48) + log-rFFT(16) + Haar s=2(8) + Haar s=4(8) + lag-1 bilinear(16) = 144-D
    -> orthogonal dual projections W_reg (24-D regime) and W_auth (24-D Nyquist-gated syntactic fingerprint)
    + 3-D wavelet/half-split changepoint flux -> 3-class head (0=Human, 1=Hybrid, 2=PureLLM).
  - Native 32-step midpoint Integrated Gradients over the 12 pure cadence channels + 3 symbolic clause phases (15 channels total),
    paired with native multi-scale Haar wavelet changepoint switch localization.
"""
from __future__ import annotations

import math
from pathlib import Path
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cjk_tokenizer import effective_word_count, has_cjk, tokenize_cjk_sentence_to_ids

VOCAB_SIZE = 48
MAX_SENTS_FT = 48
MAX_TOKS_FT = 48
NYQUIST_MIN_SENTS = 24

V30_CHANNELS = (
    "sent_word_count",
    "crisp_anchor_le16",
    "mid_bloat_20_32",
    "long_elaboration_ge40",
    "comma_clause_density",
    "semicolon_colon_dash",
    "nominalization_suffix_rate",
    "passive_aux_participle_rate",
    "quant_citation_density",
    "subordinate_clause_rate",
    "bare_demonstrative_opener",
    "discourse_connective_opener",
    "clause_opening_phase",
    "clause_body_phase",
    "sentence_tail_closure_phase",
)

V30_ADVICE = (
    "Vary overall sentence length by pairing compact claim anchors with multi-clause empirical evidence.",
    "Introduce a crisp <=16-word anchor sentence to break uniform medium-length prose runs.",
    "Break 20–32-word medium-sentence concentration into asymmetric short-anchor and long-evidence pairs.",
    "Balance >=40-word multi-clause elaboration with a direct quantitative or methodological statement.",
    "Reduce symmetric comma-delimited participial or appositive clause chaining within the sentence.",
    "Use colons, semicolons, or em-dashes deliberately to contrast clauses rather than padding rhythm.",
    "Replace abstract nominalization chains (-tion/-ment/-ity/-ness) with concrete domain subjects and active verbs.",
    "Vary passive auxiliary-participle constructions by stating the experimental actor or measured entity directly.",
    "Anchor claims with specific measured quantities, units, intervals, or primary literature citations.",
    "Diversify subordinate and relative-clause nesting (which/whereas/although) across adjacent sentences.",
    "Replace bare demonstrative openers (This/These/It/They) with the explicit domain noun or variable.",
    "Remove formulaic sentence-initial transition adverbs (Moreover/Furthermore/Additionally) in favor of direct entity bridging.",
    "Diversify sentence-opening syntactic framing across consecutive sentences instead of repeating parallel subject starts.",
    "Break template-like mid-sentence prepositional and nominal phrasing with concrete methodological detail.",
    "Close the sentence on a concrete measured entity, mechanism, or boundary condition rather than generic commentary.",
)

TOKEN_RE = re.compile(
    r"\[\s*\d+(?:\s*[,–-]\s*\d+)*\s*\]"
    r"|\(\s*[A-Z][A-Za-z'-]+(?:\s+et\s+al\.?)?\s*,\s*(?:19|20)\d{2}[a-z]?\s*\)"
    r"|\b\d+(?:\.\d+)?%?"
    r"|[A-Za-z]+(?:'[A-Za-z]+)?"
    r"|[,;:—–().?!-]"
)

DET_ART = frozenset({"a", "an", "the"})
DET_QUANT = frozenset({"each", "every", "all", "both", "some", "any", "no", "many", "several", "few", "most", "various"})
PRON_BARE = frozenset({"this", "these", "that", "those", "it", "its", "they", "them", "their"})
PRON_AUTH = frozenset({"we", "our", "ours", "us", "i", "my"})
PREP_OF = frozenset({"of"})
PREP_LOC = frozenset({"in", "on", "at", "within", "under", "over", "between", "among", "throughout", "across", "along"})
PREP_REL = frozenset({"for", "with", "by", "from", "to", "into", "through", "during", "after", "before", "without", "via", "upon"})
CONJ_ADD = frozenset({"and", "or", "nor", "plus"})
CONJ_BUT = frozenset({"but", "yet"})
CONJ_SUB = frozenset({"although", "though", "whereas", "while", "if", "unless", "because", "since", "when", "whenever", "whether", "once"})
REL_WH = frozenset({"which", "who", "whom", "whose", "where", "wherein", "whereby", "what", "how"})
EAP_CONN = frozenset({
    "moreover", "furthermore", "additionally", "consequently", "therefore", "thus", "hence",
    "however", "nevertheless", "nonetheless", "subsequently", "meanwhile", "conversely", "notably", "importantly",
})
AUX_BE = frozenset({"is", "are", "was", "were", "be", "been", "being"})
AUX_HAVE = frozenset({"has", "have", "had", "having"})
MODAL_SET = frozenset({"can", "could", "may", "might", "must", "shall", "should", "will", "would"})
NEG_COMP = frozenset({"not", "never", "neither", "none", "than", "as", "more", "less", "least", "higher", "lower", "greater", "smaller"})

V30_GENRE_CONFORMAL_THRESHOLDS = {
    "Empirical_Research": (0.860, 0.675),
    "Review_Survey": (0.875, 0.700),
    "ClinicalTrial_MetaAnalysis": (0.870, 0.690),
    "BriefLetter_Communication": (0.850, 0.660),
    "Perspective_Thematic": (0.885, 0.720),
}


def v30_window_thresholds(width: int) -> tuple[float, float]:
    """Pure HoloCadence-1D v3.0 sliding-window 1% and 5% FWER-calibrated cutoffs by window width."""
    if width <= 8:
        return (0.960, 0.860)
    if width <= 16:
        return (0.945, 0.820)
    if width <= 24:
        return (0.930, 0.790)
    return (0.910, 0.750)


def tok_id(tok: str, idx: int, prev_comma: bool) -> int:
    """Map surface token to |Sigma|=48 content-lexicon-blind syntactic-prosodic symbol ID (0 = pad)."""
    if tok == ",":
        return 1
    if tok == ";":
        return 2
    if tok == ":":
        return 3
    if tok in ("-", "–", "—"):
        return 4
    if tok == "(":
        return 5
    if tok == ")":
        return 6
    if tok == ".":
        return 7
    if tok in ("?", "!"):
        return 8
    if tok.startswith("[") or tok.startswith("("):
        return 27
    if tok[0].isdigit():
        return 28 if ("%" in tok or "." in tok) else 29
    low = tok.lower()
    if low in DET_ART:
        return 9
    if low in DET_QUANT:
        return 10
    if low in PRON_BARE:
        return 11 if idx <= 1 else 12
    if low in PRON_AUTH:
        return 13
    if low in PREP_OF:
        return 14
    if low in PREP_LOC:
        return 15
    if low in PREP_REL:
        return 16
    if low in CONJ_ADD:
        return 17
    if low in CONJ_BUT:
        return 18
    if low in CONJ_SUB:
        return 19
    if low in REL_WH:
        return 20
    if low in EAP_CONN:
        return 21 if idx <= 2 else 22
    if low in AUX_BE:
        return 23
    if low in AUX_HAVE:
        return 24
    if low in MODAL_SET:
        return 25
    if low in NEG_COMP:
        return 26
    n = len(low)
    if tok.isupper() and n >= 2:
        return 30
    if idx > 0 and tok[0].isupper():
        return 31
    if low.endswith(("tion", "sion", "ment", "ity", "ness", "ance", "ence")):
        return 32 if n <= 8 else 33
    if low.endswith("ing") and n >= 5:
        return 34 if prev_comma else 35
    if low.endswith("ed") and n >= 4:
        return 36 if n <= 7 else 37
    if low.endswith("ly") and n >= 4:
        return 38 if idx <= 2 else 39
    if low.endswith(("al", "ic", "ive", "ous", "able", "ible", "ary", "ory")) and n >= 5:
        return 40 if n <= 8 else 41
    return 42 if n <= 3 else 43 if n <= 5 else 44 if n <= 7 else 45 if n <= 9 else 46 if n <= 12 else 47


def _encode_one_sentence(sentence: str) -> tuple[np.ndarray, np.ndarray, float]:
    sym_row = np.zeros(MAX_TOKS_FT, dtype=np.uint8)
    scal_row = np.zeros(12, dtype=np.float32)
    if has_cjk(sentence):
        id_pairs = tokenize_cjk_sentence_to_ids(sentence, tok_id)
        if not id_pairs:
            return sym_row, scal_row, 0.0
        pid = 0
        wl, nc, ns, nn_c, npa, nnu, nsu, nb, ne = 0, 0, 0, 0, 0, 0, 0, 0, 0
        for ti, (tid, is_w) in enumerate(id_pairs[:MAX_TOKS_FT]):
            sym_row[ti] = tid
            if is_w:
                wl += 1
            if tid == 1:
                nc += 1
            elif tid in (2, 3, 4):
                ns += 1
            elif tid in (32, 33):
                nn_c += 1
            elif tid in (36, 37) and pid == 23:
                npa += 1
            elif tid in (27, 28, 29):
                nnu += 1
            elif tid in (19, 20):
                nsu += 1
            elif tid == 11:
                nb += 1
            elif tid in (21, 22):
                ne += 1
            pid = tid
        nw = max(effective_word_count(sentence), 1)
        denom_tok = max(wl, 1)
        scal_row[:] = [
            nw / 30.0,
            float(nw <= 16),
            float(20 <= nw <= 32),
            float(nw >= 40),
            nc / 4.0,
            ns / 2.0,
            nn_c / denom_tok,
            npa / denom_tok,
            nnu / 3.0,
            nsu / 3.0,
            float(nb > 0),
            float(ne > 0),
        ]
        return sym_row, scal_row, 1.0

    toks = TOKEN_RE.findall(sentence)
    if not toks:
        return sym_row, scal_row, 0.0
    pc, pid = False, 0
    wl, nc, ns, nn_c, npa, nnu, nsu, nb, ne = 0, 0, 0, 0, 0, 0, 0, 0, 0
    for ti, tk in enumerate(toks[:MAX_TOKS_FT]):
        tid = tok_id(tk, ti, pc)
        sym_row[ti] = tid
        if tk[0].isalpha():
            wl += 1
        if tid == 1:
            nc += 1
        elif tid in (2, 3, 4):
            ns += 1
        elif tid in (32, 33):
            nn_c += 1
        elif tid in (36, 37) and pid == 23:
            npa += 1
        elif tid in (27, 28, 29):
            nnu += 1
        elif tid in (19, 20):
            nsu += 1
        elif tid == 11:
            nb += 1
        elif tid in (21, 22):
            ne += 1
        pc, pid = (tid == 1), tid
    nw = max(wl, 1)
    scal_row[:] = [
        nw / 30.0,
        float(nw <= 16),
        float(20 <= nw <= 32),
        float(nw >= 40),
        nc / 4.0,
        ns / 2.0,
        nn_c / nw,
        npa / nw,
        nnu / 3.0,
        nsu / 3.0,
        float(nb > 0),
        float(ne > 0),
    ]
    return sym_row, scal_row, 1.0


def encode_sentence_sequence(sentences: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode an arbitrary-length sequence of N sentences into (sym[N,48], scal[N,12], msk[N]) without truncation."""
    n = len(sentences)
    sym = np.zeros((n, MAX_TOKS_FT), dtype=np.uint8)
    scal = np.zeros((n, 12), dtype=np.float32)
    msk = np.zeros(n, dtype=np.float32)
    for si, s in enumerate(sentences):
        sym[si], scal[si], msk[si] = _encode_one_sentence(s)
    return sym, scal, msk


def _reflect_horizon_indices(n: int, target: int = MAX_SENTS_FT) -> list[int]:
    """Non-cyclic palindrome edge-mirror indices of length `target` over `0..n-1`.

    Guarantees |idx[t+1] - idx[t]| <= 1 everywhere (zero wrap-around boundary jump)
    and uniform per-sentence representation weight across short paragraph horizons.
    """
    if n <= 0:
        return []
    if n == 1:
        return [0] * target
    cycle = list(range(n)) + list(range(n - 1, -1, -1))  # length 2*n, uniform 2x weight
    reps = (target + len(cycle) - 1) // len(cycle)
    return (cycle * reps)[:target]


def encode_sentence_horizon(
    sentences: list[str],
    upsample_short: bool = False,
    pad_mode: str = "linspace",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode sentences into fixed W=48 horizon tensors (sym[48,48], scal[48,12], msk[48])."""
    n = len(sentences)
    if n > MAX_SENTS_FT:
        idxs = np.linspace(0, n - 1, MAX_SENTS_FT, dtype=int).tolist()
        selected = [sentences[i] for i in idxs]
    elif upsample_short and 0 < n < MAX_SENTS_FT:
        if pad_mode == "reflect":
            idxs = _reflect_horizon_indices(n, MAX_SENTS_FT)
        else:
            idxs = np.linspace(0, n - 1, MAX_SENTS_FT, dtype=int).tolist()
        selected = [sentences[i] for i in idxs]
    else:
        selected = sentences[:MAX_SENTS_FT]

    sym = np.zeros((MAX_SENTS_FT, MAX_TOKS_FT), dtype=np.uint8)
    scal = np.zeros((MAX_SENTS_FT, 12), dtype=np.float32)
    msk = np.zeros(MAX_SENTS_FT, dtype=np.float32)
    for si, s in enumerate(selected):
        sym[si], scal[si], msk[si] = _encode_one_sentence(s)
    return sym, scal, msk


class HoloCadenceV30Net(nn.Module):
    """Production HoloCadence-1D symbolic-spectral & Haar wavelet network."""

    def __init__(self) -> None:
        super().__init__()
        self.sym_emb = nn.Embedding(VOCAB_SIZE, 16, padding_idx=0)
        self.intra_c3 = nn.Conv1d(16, 16, kernel_size=3, padding=1)
        self.intra_c5 = nn.Conv1d(16, 16, kernel_size=5, padding=2)
        self.intra_proj = nn.Linear(96, 24)

        self.tcn1 = nn.Conv1d(36, 48, kernel_size=3, dilation=1, padding=1)
        self.tcn2 = nn.Conv1d(48, 48, kernel_size=3, dilation=2, padding=2)
        self.tcn3 = nn.Conv1d(48, 48, kernel_size=3, dilation=4, padding=4)

        self.trunk = nn.Sequential(nn.Linear(144, 64), nn.GELU(), nn.Dropout(0.12))
        self.W_reg = nn.Linear(64, 24, bias=False)
        self.W_auth = nn.Linear(64, 24, bias=False)
        self.cls_head = nn.Linear(27, 3)  # 0=Human, 1=Hybrid, 2=PureLLM

    def extract_clause_phases(self, sym: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute the 3 sub-sentence symbolic clause phase vectors (open_p, mean_p, tail_p) each of shape (B, M, 32)."""
        B, M, L = sym.shape
        fs = sym.long().reshape(B * M, L)
        tm = (fs > 0).float().unsqueeze(1)
        e = self.sym_emb(fs).transpose(1, 2) * tm
        c = torch.cat([F.gelu(self.intra_c3(e)), F.gelu(self.intra_c5(e))], dim=1) * tm

        open_p = c[:, :, :5].mean(dim=2).reshape(B, M, 32)
        mean_p = (c.sum(dim=2) / tm.sum(dim=2).clamp(min=1.0)).reshape(B, M, 32)
        lens = tm.squeeze(1).sum(dim=1).long().clamp(min=1)
        ig = torch.arange(L, device=sym.device).unsqueeze(0)
        tail_m = ((ig >= (lens.unsqueeze(1) - 6).clamp(min=0)) & (ig < lens.unsqueeze(1))).float().unsqueeze(1)
        tail_p = ((c * tail_m).sum(dim=2) / tail_m.sum(dim=2).clamp(min=1.0)).reshape(B, M, 32)
        return open_p, mean_p, tail_p

    def forward_from_phases(
        self,
        open_p: torch.Tensor,
        mean_p: torch.Tensor,
        tail_p: torch.Tensor,
        scal: torch.Tensor,
        msk: torch.Tensor,
        phase_gates: torch.Tensor | None = None,
    ):
        """Run TCN + spectral-wavelet manifold head from precomputed clause phases (supports exact 15-channel IG)."""
        if phase_gates is not None:
            open_p = open_p * phase_gates[:, :, 0:1]
            mean_p = mean_p * phase_gates[:, :, 1:2]
            tail_p = tail_p * phase_gates[:, :, 2:3]

        M = scal.shape[1]
        intra = F.gelu(self.intra_proj(torch.cat([open_p, mean_p, tail_p], dim=2)))
        H = torch.cat([intra, scal], dim=2) * msk.unsqueeze(2)
        me = msk.unsqueeze(1)
        x = H.transpose(1, 2)
        u1 = F.gelu(self.tcn1(x)) * me
        u2 = (F.gelu(self.tcn2(u1)) + u1) * me
        u = (F.gelu(self.tcn3(u2)) + u2) * me

        den = me.sum(dim=2).clamp(min=1.0)
        um = u.sum(dim=2) / den
        us = torch.sqrt(((u - um.unsqueeze(2)) ** 2 * me).sum(dim=2) / den + 1e-5)

        uc = (u[:, :16, :] - um[:, :16].unsqueeze(2)) * me
        fft_b = torch.log1p(torch.fft.rfft(uc, dim=2).abs()[:, :, 1:].mean(dim=2))

        k2 = torch.tensor([[[-1.0, -1.0, 1.0, 1.0]]], device=u.device).repeat(8, 1, 1) / 2.0
        k4 = torch.tensor([[[-1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0]]], device=u.device).repeat(8, 1, 1) / 4.0
        h2 = F.conv1d(u[:, :8, :], k2, padding=1, groups=8).abs()
        h2 = (h2 * me[:, :, : h2.shape[2]]).max(dim=2).values
        h4 = F.conv1d(u[:, 8:16, :], k4, padding=3, groups=8).abs()
        h4 = (h4 * me[:, :, : h4.shape[2]]).max(dim=2).values

        adj = (u[:, :16, :-1] * u[:, :16, 1:] * (me[:, :, :-1] * me[:, :, 1:])).sum(dim=2) / (den - 1.0).clamp(min=1.0)
        g = self.trunk(torch.cat([um, us, fft_b, h2, h4, adj], dim=1))
        rr, ra = self.W_reg(g), self.W_auth(g)
        zr, za = F.normalize(rr, dim=-1), F.normalize(ra, dim=-1)

        mid = max(1, M // 2)
        hf = torch.norm(u[:, :, :mid].mean(dim=2) - u[:, :, mid:].mean(dim=2), dim=1, keepdim=True) / math.sqrt(48.0)
        flux_vec = torch.cat([h2.mean(dim=1, keepdim=True), h4.max(dim=1, keepdim=True).values, hf], dim=1)
        logits = self.cls_head(torch.cat([rr, flux_vec], dim=1))
        return logits, zr, za, u, h2, h4

    def forward_detailed(self, sym: torch.Tensor, scal: torch.Tensor, msk: torch.Tensor):
        open_p, mean_p, tail_p = self.extract_clause_phases(sym)
        logits, zr, za, u, h2, h4 = self.forward_from_phases(open_p, mean_p, tail_p, scal, msk)
        B = sym.shape[0]
        flux_scalars = []
        for bi in range(B):
            n_act = max(4, int(msk[bi].sum().item()))
            m2 = max(2, n_act // 2)
            hf_act = float(torch.norm(u[bi, :, :m2].mean(dim=1) - u[bi, :, m2:n_act].mean(dim=1)).item() / math.sqrt(48.0))
            fl_s = float(0.35 * h2[bi].mean().item() + 0.35 * h4[bi].max().item() + 0.30 * hf_act)
            flux_scalars.append(fl_s)
        return logits, zr, za, flux_scalars

    def forward(self, sym: torch.Tensor, scal: torch.Tensor, msk: torch.Tensor):
        open_p, mean_p, tail_p = self.extract_clause_phases(sym)
        logits, zr, za, _, _, _ = self.forward_from_phases(open_p, mean_p, tail_p, scal, msk)
        return logits, zr, za


def _cusum_split_index(states_n_by_d: np.ndarray) -> int:
    """Native multivariate L2 CUSUM boundary estimator over HoloCadenceV30Net TCN sentence states."""
    n = states_n_by_d.shape[0]
    if n < 4:
        return 1
    centered = states_n_by_d - states_n_by_d.mean(axis=0, keepdims=True)
    csum = np.cumsum(centered, axis=0)[:-1]
    ks = np.arange(1, n, dtype=np.float64)[:, None]
    scale = np.sqrt(ks * (n - ks) / float(n))
    norms = np.linalg.norm(csum / np.maximum(scale, 1e-6), axis=1)
    # Guard extreme 1-sentence edges when n >= 8
    lo = 2 if n >= 8 else 0
    hi = (n - 2) if n >= 8 else (n - 1)
    best = lo + int(np.argmax(norms[lo:hi]))
    return max(1, min(n - 1, best + 1))


def _haar_flux_curve(states_n_by_d: np.ndarray) -> np.ndarray:
    """Multi-scale Haar wavelet changepoint flux curve across sentence boundaries 1..N-1."""
    n = states_n_by_d.shape[0]
    curve = np.zeros(max(1, n - 1), dtype=np.float64)
    if n < 4:
        return curve
    for k in range(1, n):
        acc = 0.0
        w_sum = 0.0
        for scale, wt in ((2, 0.30), (4, 0.40), (8, 0.30)):
            half = min(scale, k, n - k)
            if half >= 1:
                left_m = states_n_by_d[k - half : k].mean(axis=0)
                right_m = states_n_by_d[k : k + half].mean(axis=0)
                acc += wt * float(np.linalg.norm(left_m - right_m)) / math.sqrt(48.0)
                w_sum += wt
        curve[k - 1] = acc / max(w_sum, 1e-6)
    return curve


class HoloCadenceV30Runtime:
    """CPU runtime wrapper for HoloCadence-1D v3.0 document, multi-chunk, window, Haar switch, and native 15-channel IG."""

    def __init__(self, weights_path: Path) -> None:
        self.net = HoloCadenceV30Net()
        state = torch.load(Path(weights_path), weights_only=True, map_location="cpu")
        self.net.load_state_dict(state)
        self.net.eval()

    @staticmethod
    def thresholds(genre: str) -> tuple[float, float]:
        return V30_GENRE_CONFORMAL_THRESHOLDS.get(genre, V30_GENRE_CONFORMAL_THRESHOLDS["Empirical_Research"])

    @torch.no_grad()
    def score_windows(
        self,
        sentences: list[str],
        starts: list[int],
        width: int,
        pad_mode: str = "linspace",
    ) -> list[float]:
        """Batch-evaluate Nyquist-48 resampled sliding windows and return P(PureLLM) per window."""
        if not starts or len(sentences) < 4:
            return []
        batch = [
            encode_sentence_horizon(sentences[st : st + width], upsample_short=True, pad_mode=pad_mode)
            for st in starts
        ]
        sym_t = torch.from_numpy(np.stack([b[0] for b in batch], axis=0))
        scal_t = torch.from_numpy(np.stack([b[1] for b in batch], axis=0))
        msk_t = torch.from_numpy(np.stack([b[2] for b in batch], axis=0))
        logits, _, _ = self.net(sym_t, scal_t, msk_t)
        probs = F.softmax(logits, dim=-1).numpy()
        return [float(p) for p in probs[:, 2]]

    @torch.no_grad()
    def score_nonhuman_blocks(
        self,
        blocks: list[list[str]],
        pad_mode: str = "reflect",
    ) -> list[dict]:
        """Batch-evaluate arbitrary sentence blocks using mirror-reflected W=48 horizons for p_nonhuman = 1 - P(Human)."""
        if not blocks:
            return []
        batch = [encode_sentence_horizon(blk, upsample_short=True, pad_mode=pad_mode) for blk in blocks]
        sym_t = torch.from_numpy(np.stack([b[0] for b in batch], axis=0))
        scal_t = torch.from_numpy(np.stack([b[1] for b in batch], axis=0))
        msk_t = torch.from_numpy(np.stack([b[2] for b in batch], axis=0))
        logits, _, _ = self.net(sym_t, scal_t, msk_t)
        probs = F.softmax(logits, dim=-1).numpy()
        return [
            {
                "nonhuman_prob": float(1.0 - pr[0]),
                "hybrid_prob": float(pr[1]),
                "pure_llm_prob": float(pr[2]),
            }
            for pr in probs
        ]

    def diagnostics(
        self,
        rows: list,
        para_fused_scores: list[float] | None = None,
        nms_min_dist: int = 4,
    ) -> tuple[dict | None, list[dict]]:
        """100% Native HoloCadence-1D Haar + Multi-Peak Top-K NMS Switch Localization & 32-Step Midpoint 15-Channel IG."""
        n = len(rows)
        if n < 4:
            return None, []

        sentences = [r.text for r in rows]
        sym_np, scal_np, msk_np = encode_sentence_sequence(sentences)
        sym_t = torch.from_numpy(sym_np[None])
        scal_base = torch.from_numpy(scal_np[None])
        msk_t = torch.from_numpy(msk_np[None])

        with torch.no_grad():
            open_p, mean_p, tail_p = self.net.extract_clause_phases(sym_t)
            _, _, _, u_full, _, _ = self.net.forward_from_phases(open_p, mean_p, tail_p, scal_base, msk_t)
            states_nd = u_full[0, :, :n].T.numpy()  # (N, 48)

            # 16-block representation delta_l1 on HoloCadenceV30Net TCN manifold
            edges = np.linspace(0, n, 17, dtype=int)
            blocks = []
            for bi in range(16):
                a, b = int(edges[bi]), int(edges[bi + 1])
                if b <= a:
                    a = min(n - 1, a)
                    b = a + 1
                blocks.append(states_nd[a:b].mean(axis=0))
            blocks_arr = np.stack(blocks, axis=0)
            deltas = np.abs(np.diff(blocks_arr, axis=0)).sum(axis=1).tolist()

            block_idx = int(np.argmax(deltas)) + 1
            k_block = max(1, min(n - 1, round(block_idx * n / 16.0)))
            k_cusum = _cusum_split_index(states_nd)

            haar_curve = _haar_flux_curve(states_nd)
            lo = 2 if n >= 8 else 0
            hi = (n - 2) if n >= 8 else (n - 1)
            k_haar = max(1, min(n - 1, lo + int(np.argmax(haar_curve[lo:hi])) + 1))

            # Combine Haar wavelet changepoint flux + multivariate CUSUM for primary single-boundary hybrid readout
            cusum_centered = states_nd - states_nd.mean(axis=0, keepdims=True)
            csum = np.cumsum(cusum_centered, axis=0)[:-1]
            ks = np.arange(1, n, dtype=np.float64)[:, None]
            cusum_curve = np.linalg.norm(csum / np.maximum(np.sqrt(ks * (n - ks) / float(n)), 1e-6), axis=1)
            h_norm = haar_curve / max(float(haar_curve.max()), 1e-6)
            c_norm = cusum_curve / max(float(cusum_curve.max()), 1e-6)
            joint_curve = 0.60 * h_norm + 0.40 * c_norm
            k_hybrid = max(1, min(n - 1, lo + int(np.argmax(joint_curve[lo:hi])) + 1))

            # Multi-peak Joint Haar Wavelet + Paragraph-Fused Posterior First-Difference Top-K NMS (min_dist >= 4 sents)
            raw_jump = np.zeros(max(1, n - 1), dtype=np.float64)
            if para_fused_scores is not None and len(para_fused_scores) == n:
                s_arr = np.asarray(para_fused_scores, dtype=np.float64)
                for k_b in range(1, n):
                    h_w = min(3, k_b, n - k_b)
                    local_diff = abs(float(s_arr[k_b] - s_arr[k_b - 1]))
                    win_diff = abs(float(s_arr[k_b : k_b + h_w].mean() - s_arr[k_b - h_w : k_b].mean()))
                    raw_jump[k_b - 1] = 0.55 * local_diff + 0.45 * win_diff
                if float(s_arr.max() - s_arr.min()) >= 0.08 and float(raw_jump.max()) > 1e-6:
                    g_norm = raw_jump / max(float(raw_jump.max()), 1e-6)
                    nms_curve = 0.50 * h_norm + 0.50 * g_norm
                else:
                    nms_curve = h_norm.copy()
            else:
                nms_curve = h_norm.copy()

            interior_slice = nms_curve[lo:hi]
            if len(interior_slice) > 0:
                prom_thr = max(0.45, float(np.median(interior_slice) + 0.65 * np.std(interior_slice)))
            else:
                prom_thr = 0.45
            cand_indices = []
            for idx_c in range(lo, hi):
                val = float(nms_curve[idx_c])
                left_ok = idx_c == 0 or val >= float(nms_curve[idx_c - 1]) - 1e-9
                right_ok = idx_c == len(nms_curve) - 1 or val >= float(nms_curve[idx_c + 1]) - 1e-9
                if left_ok and right_ok and val >= prom_thr:
                    cand_indices.append(idx_c)
            cand_indices.sort(key=lambda ix_c: -float(nms_curve[ix_c]))
            max_peaks = max(1, min(8, n // max(4, nms_min_dist + 1)))
            selected_ks: list[int] = []
            for ix_c in cand_indices:
                k_cand = ix_c + 1
                if all(abs(k_cand - prev_k) >= nms_min_dist for prev_k in selected_ks):
                    selected_ks.append(k_cand)
                    if len(selected_ks) >= max_peaks:
                        break
            if not selected_ks:
                selected_ks = [max(1, min(n - 1, lo + int(np.argmax(nms_curve[lo:hi])) + 1))]

        def _mk_point(after_k: int) -> dict:
            return dict(
                normalized_location=round(after_k / float(n), 6),
                after_sentence=int(after_k),
                before_text=rows[after_k - 1].text,
                after_text=rows[after_k].text,
            )

        multi_peaks = []
        for rank_i, k_pk in enumerate(selected_ks, start=1):
            multi_peaks.append(
                dict(
                    rank=rank_i,
                    normalized_location=round(k_pk / float(n), 6),
                    after_sentence=int(k_pk),
                    boundary_score=round(float(nms_curve[k_pk - 1]), 6),
                    haar_flux=round(float(haar_curve[k_pk - 1]), 6),
                    posterior_jump=round(float(raw_jump[k_pk - 1]), 6),
                    before_text=rows[k_pk - 1].text,
                    after_text=rows[k_pk].text,
                )
            )
        multi_peaks.sort(key=lambda item: item["after_sentence"])

        switches = {
            "haar": _mk_point(k_haar),
            "cusum": _mk_point(k_cusum),
            "block": _mk_point(k_block),
            "hybrid": _mk_point(k_hybrid),
            "multi_peak_nms": multi_peaks,
            "delta_l1": [round(float(d), 6) for d in deltas],
            "haar_peak_flux": round(float(haar_curve[k_haar - 1]), 6),
        }

        # 32-step midpoint Integrated Gradients wrt z_15 = [scal (12 pure cadence channels), phase_gates (3 symbolic clause phases)]
        z_target = torch.cat([scal_base[0], torch.ones((n, 3), dtype=torch.float32)], dim=1)  # (N, 15)
        total_grad = torch.zeros_like(z_target)
        steps = 32
        batch_sz = max(1, min(steps, 2048 // max(1, n)))

        for st in range(0, steps, batch_sz):
            b_end = min(steps, st + batch_sz)
            b_len = b_end - st
            alphas = (torch.arange(st, b_end, dtype=torch.float32)[:, None, None] + 0.5) / float(steps)  # (b_len, 1, 1)
            z_scaled = (alphas * z_target.unsqueeze(0)).detach().requires_grad_(True)  # (b_len, N, 15)
            scal_step = z_scaled[:, :, :12]
            gates_step = z_scaled[:, :, 12:]
            logits_step, _, _, _, _, _ = self.net.forward_from_phases(
                open_p.expand(b_len, -1, -1),
                mean_p.expand(b_len, -1, -1),
                tail_p.expand(b_len, -1, -1),
                scal_step,
                msk_t.expand(b_len, -1),
                phase_gates=gates_step,
            )
            # Non-human structural log-odds: log(P(Hybrid) + P(PureLLM)) - log(P(Human))
            non_human_logit = torch.logsumexp(logits_step[:, 1:], dim=-1) - logits_step[:, 0]
            grad, = torch.autograd.grad(non_human_logit.sum(), z_scaled)
            total_grad += grad.sum(dim=0).detach()

        ig = ((total_grad * z_target) / float(steps)).numpy()  # (N, 15)
        magnitudes = np.abs(ig).sum(axis=1)
        top = []
        for j in np.argsort(-magnitudes, kind="stable")[:5]:
            ch_idx = int(np.abs(ig[j]).argmax())
            top.append(
                dict(
                    rows[j]._asdict(),
                    magnitude=float(magnitudes[j]),
                    attribution=[round(float(v), 6) for v in ig[j].tolist()],
                    dominant_channel=V30_CHANNELS[ch_idx],
                    explanation=V30_ADVICE[ch_idx],
                )
            )
        return switches, top

    @torch.no_grad()
    def score_document(
        self,
        sentences: list[str],
        harmonized_genre: str = "Empirical_Research",
        window_v30_probs: list[float] | None = None,
    ) -> dict | None:
        """Compute full-text & multi-chunk HoloCadence-1D v3.0 predictions, Haar flux, and Nyquist-gated z_author."""
        n_sents = len(sentences)
        if n_sents < 4:
            return None

        sym, scal, msk = encode_sentence_horizon(sentences, upsample_short=False)
        logits, _, za, flux_list = self.net.forward_detailed(
            torch.from_numpy(sym[None]),
            torch.from_numpy(scal[None]),
            torch.from_numpy(msk[None]),
        )
        pr = F.softmax(logits, dim=-1)[0].numpy()
        p_hum, p_hyb_cls, p_pure_cls = float(pr[0]), float(pr[1]), float(pr[2])
        doc_ai_prob = float(1.0 - p_hum)
        doc_hyb_prob = float(p_hyb_cls + 0.65 * p_pure_cls)
        doc_flux = float(flux_list[0])

        max_c48_hyb = doc_hyb_prob
        max_c48_flux = doc_flux
        if n_sents > MAX_SENTS_FT:
            c_starts = list(range(0, n_sents - MAX_SENTS_FT + 1, 16))
            if c_starts[-1] != n_sents - MAX_SENTS_FT:
                c_starts.append(n_sents - MAX_SENTS_FT)
            c_batch = [encode_sentence_horizon(sentences[st : st + MAX_SENTS_FT], upsample_short=False) for st in c_starts]
            c_lg, _, _, c_fl = self.net.forward_detailed(
                torch.from_numpy(np.stack([b[0] for b in c_batch], axis=0)),
                torch.from_numpy(np.stack([b[1] for b in c_batch], axis=0)),
                torch.from_numpy(np.stack([b[2] for b in c_batch], axis=0)),
            )
            c_pr = F.softmax(c_lg, dim=-1).numpy()
            max_c48_hyb = max(doc_hyb_prob, float(np.max(c_pr[:, 1] + 0.65 * c_pr[:, 2])))
            max_c48_flux = max(doc_flux, float(max(c_fl)))

        if window_v30_probs is None and n_sents >= 16:
            w_loc = min(16, n_sents)
            w_starts = list(range(0, n_sents - w_loc + 1, 4))
            if w_starts[-1] != n_sents - w_loc:
                w_starts.append(n_sents - w_loc)
            window_v30_probs = self.score_windows(sentences, w_starts, w_loc)

        sp_sig = 0.0
        max_w = doc_ai_prob
        min_w = doc_ai_prob
        if window_v30_probs and len(window_v30_probs) >= 2:
            max_w = float(max(window_v30_probs))
            min_w = float(min(window_v30_probs))
            q25_w = float(np.percentile(window_v30_probs, 25))
            sp_sig = float(max_w * max(0.0, max_w - q25_w))

        haar_flux = round(max_c48_flux, 5)
        is_localized_splice = bool(
            n_sents >= NYQUIST_MIN_SENTS
            and min_w <= 0.30
            and (
                (sp_sig >= 0.58 and max_w >= 0.955)
                or (max_c48_hyb >= 0.48 and haar_flux >= 1.15)
            )
        )

        if is_localized_splice:
            v30_hybrid_prob = float(min(0.999, max(doc_hyb_prob, 0.50 * max_c48_hyb + 0.50 * sp_sig)))
            v30_ai_prob = float(
                max(
                    doc_ai_prob,
                    min(0.995, 0.55 * v30_hybrid_prob + 0.35 * max_w + 0.10 * min(1.0, haar_flux / 2.0)),
                )
            )
        else:
            v30_hybrid_prob = doc_hyb_prob
            v30_ai_prob = doc_ai_prob

        nyquist_ok = bool(n_sents >= NYQUIST_MIN_SENTS)
        z_author = [round(float(x), 6) for x in za[0].tolist()] if nyquist_ok else None
        high_1pct, elev_5pct = self.thresholds(harmonized_genre)

        return {
            "v30_ai_prob": v30_ai_prob,
            "v30_raw_doc_ai_prob": doc_ai_prob,
            "v30_hybrid_prob": v30_hybrid_prob,
            "v30_class_probs": {
                "human": round(p_hum, 6),
                "hybrid": round(p_hyb_cls, 6),
                "pure_llm": round(p_pure_cls, 6),
            },
            "v30_haar_changepoint_flux": haar_flux,
            "hybrid_splice_alert": is_localized_splice,
            "nyquist_eligible": nyquist_ok,
            "syntactic_fingerprint_z_author": z_author,
            "threshold_1pct_fpr": high_1pct,
            "threshold_5pct_fpr": elev_5pct,
        }
