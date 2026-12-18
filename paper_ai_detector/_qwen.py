"""Optional local CPU extraction. Keep heavyweight imports off the matrix path."""
from functools import lru_cache
import warnings

import numpy as np

from . import ARTIFACTS

NAMES = ("Qwen/Qwen2.5-1.5B", "Qwen/Qwen2.5-1.5B-Instruct")
HELP = ("Raw spans require torch and transformers with both " + " and ".join(NAMES) +
        " cached locally. Install the qwen extra and cache both tokenizers and model "
        "weights, or pass precomputed span_features [m, 11]. No download was requested.")


@lru_cache(maxsize=1)
def _load():
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizers = [AutoTokenizer.from_pretrained(n, local_files_only=True) for n in NAMES]
        tok, second = tokenizers
        if tok.get_vocab() != second.get_vocab():
            raise ValueError("Qwen vocabularies must match")
        tok.padding_side = "right"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        models = [AutoModelForCausalLM.from_pretrained(
            n, local_files_only=True, torch_dtype=torch.float32, use_safetensors=True
        ).eval() for n in NAMES]
        if models[0].config.vocab_size != models[1].config.vocab_size:
            raise ValueError("Qwen output widths must match")
        return tok, *models
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        raise RuntimeError(HELP + " " + str(exc)) from exc


def _energies(logp):
    f = np.array(logp, dtype=float)
    f -= f.mean()
    for scale in (1, 2, 4, 8, 16):
        u = np.arange(-4 * scale, 4 * scale + 1) / scale
        w = (1 - u*u) * np.exp(-.5*u*u) / np.sqrt(scale)
        z = np.convolve(np.pad(f, 4 * scale), w, "valid")
        yield float(np.log1p(np.mean(z*z)))


def _lm(texts, tok, observer, performer):
    import torch
    batch = tok(texts, padding=True, truncation=True, max_length=160, return_tensors="pt")
    ids, mask = batch.input_ids, batch.attention_mask
    valid = mask[:, 1:].bool()
    target = ids[:, 1:][valid]
    if not valid.any(dim=1).all():
        raise ValueError("Each span needs at least two Qwen tokens")

    def hidden(model):
        h = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
        return h[:, :-1][valid]

    a, b = hidden(observer), hidden(performer)
    chunks = []
    for i in range(0, len(target), 512):
        sl = slice(i, i+512)
        l = observer.lm_head(a[sl]).float().log_softmax(-1)
        p = l.exp()
        f = performer.lm_head(b[sl]).float().log_softmax(-1)
        x = l.gather(1, target[sl, None]).flatten()
        mean = (p*l).sum(-1)
        var = (p*(l-mean[:, None]).square()).sum(-1)
        rank = (1+(l>x[:, None]).sum(-1)).float().log()
        chunks.append(torch.stack((x, mean, var, -(p*f).sum(-1), rank), 1))
    arr = torch.cat(chunks).cpu().double().numpy()
    for z in np.split(arr, valid.sum(1).cpu().numpy().cumsum()[:-1]):
        x, mu, var, cross, lr = z.T
        nll = -x.mean()
        yield [(x-mu).sum()/np.sqrt(var.sum()+1e-8), nll/max(cross.mean(), 1e-6),
               nll/max(lr.mean(), .01), nll, len(x), *_energies(x)]


def _syntax_proxy(spans):
    from .holocadence_v30 import HoloCadenceV30Runtime
    net = HoloCadenceV30Runtime(ARTIFACTS / "holocadence_v30_pivotgo.pt")
    scores = net.score_nonhuman_blocks([[s] for s in spans])
    p = np.clip([s["nonhuman_prob"] for s in scores], 1e-6, 1-1e-6)
    return np.log(p/(1-p))


def extract(spans, *, syntax_scores=None):
    """Use aligned frozen syntax emissions if supplied, else a provisional proxy."""
    if (not isinstance(spans, (list, tuple)) or not 1 <= len(spans) <= 256
            or any(not isinstance(s, str) or not s.strip() for s in spans)):
        raise ValueError("Expected 1–256 nonempty span strings")
    pair = _load()
    import torch
    with torch.inference_mode():
        if syntax_scores is None:
            warnings.warn("Using HoloCadence-1D as a syntax proxy. Raw scores lack "
                          "benchmark calibration.", RuntimeWarning, stacklevel=2)
            syntax_scores = _syntax_proxy(spans)
        if np.shape(syntax_scores) != (len(spans),):
            raise ValueError("Expected one syntax emission per span")
        lm = [row for i in range(0, len(spans), 4) for row in _lm(spans[i:i+4], *pair)]
    x = np.column_stack((syntax_scores, lm))
    if not np.isfinite(x).all():
        raise ValueError("Non-finite span emissions")
    return x
