"""Adaptive-profile dual-stream localization. Frozen matrix inference needs only NumPy."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from . import ARTIFACTS

WEIGHTS = ARTIFACTS / "ap_ds_hsmm_v2_1_clean.json"


class _Linear:
    """Standardize, then apply an affine regression or binary logit."""
    def __init__(self, data):
        self.mean, self.scale, self.coef, self.intercept = (
            np.asarray(data[k]) for k in ("mean", "scale", "coef", "intercept")
        )

    def predict(self, x):
        return ((x - self.mean) / self.scale) @ self.coef.T + self.intercept

    def decision_function(self, x):
        return self.predict(x).ravel()


class _Forest:
    """Traverse all numerical trees together. Leaf values include shrinkage."""
    def __init__(self, data):
        self.baseline = data["baseline"]
        trees = data["trees"]
        lengths = [len(t["value"]) for t in trees]
        self.roots = np.cumsum([0] + lengths[:-1])
        offsets = np.repeat(self.roots, lengths)

        def column(key):
            return np.concatenate([t[key] for t in trees])

        self.feature = column("feature_idx")
        self.threshold = column("num_threshold")
        self.left = offsets + column("left")
        self.right = offsets + column("right")
        self.leaf = column("is_leaf").astype(bool)
        self.value = column("value")
        self.depth_limit = max(lengths)

    def decision_function(self, x):
        # Inputs are finite. Equality goes left, as in the training predictor.
        nodes = np.broadcast_to(self.roots, (len(x), len(self.roots)))
        rows = np.arange(len(x))[:, None]
        for _ in range(self.depth_limit):
            done = self.leaf[nodes]
            if done.all():
                scores = np.column_stack((np.full(len(x), self.baseline), self.value[nodes]))
                return scores.cumsum(axis=1)[:, -1]
            left = x[rows, self.feature[nodes]] <= self.threshold[nodes]
            nodes = np.where(done, nodes, np.where(left, self.left[nodes], self.right[nodes]))
        raise ValueError("Invalid tree traversal")


def nuisance(X):
    assert X.ndim==2 and X.shape[1]==11
    L = np.clip(X[:,5], 4, 160)
    return np.c_[L,np.log1p(L),np.sqrt(L),1/np.sqrt(L)]


class _Fusion:
    def __init__(self, data):
        self.location = _Linear(data["location"])
        self.scale = _Linear(data["scale"])
        self.sigma = np.asarray(data["sigma"])
        self.heads = [_Linear(head) for head in data["heads"]]
        self.lr = _Linear(data["lr"])
        self.tree = _Forest(data["tree"])

    @staticmethod
    def raw(X):
        # Curvature already has token-variance normalization upstream.
        # Model remaining length dependence, never multiply intensive scores by L.
        syn,cur,bino,lrr,nll = X[:,:5].T
        return np.c_[syn,cur,bino,lrr,nll,X[:,6:11],nll/bino.clip(.05),nll/lrr.clip(.05)]

    def features(self,X):
        B = nuisance(X)
        z = ((self.raw(X)-self.location.predict(B))/self.sigma /
             np.sqrt(self.scale.predict(B).clip(.32,3.5))).clip(-5,5)
        L = np.log(B[:,0:1]/48)
        # Deep negative curvature can also indicate a perturbed machine span.
        a,b,c = z[:,0:1],z[:,[2,3,4,10,11]],z[:,[1,5,6,7,8,9]]
        blocks = [np.c_[u, u*L,abs(u)] for u in (a,b,c)]
        F = np.c_[*blocks,
                  z[:,1:2]*z[:,2:4],z[:,2:3]*z[:,3:4],X[:,2:5]]
        return F,blocks

    def transform(self,X):
        f,blocks = self.features(X)
        heads = [clf.decision_function(u) for clf,u in zip(self.heads,blocks)]
        return np.c_[self.lr.decision_function(f),self.tree.decision_function(f),
                     *heads,nuisance(X)]


class _Evidence:
    def __init__(self, data, blend):
        self.blend = blend
        self.floor, self.width = data["floor"], data["width"]
        self.loc, self.sd = data["loc"], data["sd"]
        self.centers = np.asarray(data["centers"])
        self.sds = np.asarray(data["sds"])
        self.noise = _Linear(data["noise"])
        self.norm = data["norm"]

    def precision(self,z):
        return 1/(.45+.55*self.noise.predict(z[:,5:]).clip(.35,2.5))

    def mix(self,z):
        return (1-self.blend)*z[:,0]+self.blend*z[:,1]

    def smooth(self,v):
        return self.floor+self.width*np.logaddexp(0,(v-self.floor)/self.width)

    def bound(self,v):
        # Limit the leverage of an extreme positive on a shared machine center.
        return 3.5*np.tanh((v-self.loc)/(3.5*self.sd))

    def prepare(self,z):
        v = self.bound(self.smooth(self.mix(z)))
        w = self.precision(z)/self.norm
        streams = (z[:,2:5]/self.sds).clip(-3,4)
        return v,w,edges(v,w,streams),self.centers


def edges(v,w,streams):
    """Studentized weighted Haar contrasts and adjacent three-stream jumps."""
    m = len(v)
    H = np.zeros(m)
    A = np.r_[0,np.cumsum(w*v)]
    W = np.r_[0,np.cumsum(w)]
    scale = np.sqrt((10+np.sum(w*(v-np.average(v,weights=w))**2))/(10+m-1))
    for k in (1,2,4,8):
        if m<2*k:
            break
        a,b = W[k:-k]-W[:-2*k], W[2*k:]-W[k:-k]
        delta = (A[k:-k]-A[:-2*k])/a-(A[2*k:]-A[k:-k])/b
        sl = slice(k,m-k+1)
        H[sl] = np.maximum(H[sl],abs(delta)/(scale*np.sqrt(1/a+1/b)))
    J = np.sqrt(np.mean(np.diff(streams,axis=0)**2,axis=1)/(1/w[1:]+1/w[:-1]))
    return np.tanh(.8*(H[1:]-1.1)+.6*(J-1))


def seeds(m):
    return _seeds(m) if m <= 32 else _seeds.__wrapped__(m)


@lru_cache(maxsize=32)
def _seeds(m):
    if m<=11:
        p = ((np.arange(2**m)[:,None]>>np.arange(m))&1).astype(float)
    else:
        # Every constant, one-cut and two-cut path, both orientations.
        a,b = np.triu_indices(m,1)
        i = np.arange(m)
        intervals = ((i>=a[:,None]) & (i<b[:,None])).astype(float)
        p = np.vstack([np.zeros(m),np.ones(m),intervals,1-intervals])
    return p,structure(p)


def structure(P):
    changes = abs(np.diff(P,axis=1))
    ones = np.ones((len(P),1))
    single = (np.c_[ones,changes]*np.c_[changes,ones]).sum(1)
    return changes,single


def viterbi(x,beta,duration):
    """Best mixed path at fixed means/variance for each initialization.
    0,1 = mixed ending human (one, longer), 2,3 = machine analogues.
    4,5 = pure prefixes. Both constants are already profiled separately.
    """
    n,m = x.shape
    h = H = a = A = np.full(n,-np.inf)
    pure = x[:,0].copy()
    trace = []
    for t,b in enumerate(beta,1):
        prior = duration if t==1 else 0.
        ha,ah = np.maximum(h-duration,H),np.maximum(a-duration,A)
        trace.append(np.array([np.where(pure-prior>ah,5,2+(A>a-duration)),
                               (H>h).astype(int),
                               np.where(-prior>ha,4,(H>h-duration).astype(int)),
                               2+(A>a)], dtype=np.int8))
        h,H,a,A = (np.maximum(pure-prior,ah)-b,np.maximum(h,H),
                   np.maximum(-prior,ha)-b+x[:,t],np.maximum(a,A)+x[:,t])
        pure += x[:,t]
    s = np.argmax([h-duration,H,a-duration,A],axis=0)
    out = np.empty_like(x)
    col = np.arange(n)
    for t in range(m-1,-1,-1):
        out[:,t] = ((s>=2)&(s<=3))|(s==5)
        if t:
            s = np.where(s>=4,s,trace[t-1][s.clip(max=3),col])
    return out


def _decode(item,cfg):
    v,w,edge,centers = item
    m = len(v)
    # Extreme-value adjustment anchored at the typical RAID length.
    beta = np.maximum(.025,cfg['switch'] + cfg['log_m']*np.log(m/8)-cfg['edge']*edge)
    duration = cfg['singleton']
    lam = cfg['prior']
    # Gaussian EB centers with train-estimated locations. Profile a common
    # variance under an inverse-gamma shrinkage penalty toward human variance 1.
    nu = cfg['df']
    wv = w*v
    mass,total = w.sum(),wv.sum()
    base = nu+w@(v*v)+lam*(centers@centers)
    factor = .5*(m+nu)

    def profile(P,stats):
        changes,single = stats
        d1 = P@w+lam
        d0 = mass+2*lam-d1
        u1 = P@wv+lam*centers[1]
        u0 = total+lam*centers.sum()-u1
        a,b = u0/d0,u1/d1
        # Isotonic projection only when reversed. No fixed mid-point.
        bad = a>b
        a[bad] = b[bad] = (total+lam*centers.sum())/(mass+2*lam)
        rss = (base-u0*a-u1*b).clip(nu)
        penalty = changes@beta+duration*single
        penalty += cfg['whole']*(P.sum(1)==m)
        return factor*np.log(rss)+penalty,a,b,rss

    P,S = seeds(m)
    loss,a,b,rss = profile(P,S)
    k = 1+loss[1:].argmin()
    best,path,null = loss[k],P[k],loss[0]
    if m>11:
        seen = set()
        for it in range(12):
            # All starts receive a variance and center update, then a DP.
            x = (factor/rss)[:,None]*(b-a)[:,None]*(2*v-a[:,None]-b[:,None])*w
            if it==0:
                x = np.vstack([x, w*centers[1]*(v-.5*centers[1])])
            Q = viterbi(x,beta,duration)
            unique,idx = np.unique(np.packbits(Q.astype(np.uint8),axis=1),axis=0,return_index=True)
            fresh = []
            for r,j in zip(unique,idx):
                key = r.tobytes()
                if key not in seen and Q[j].any():
                    seen.add(key)
                    fresh.append(j)
            if not fresh:
                break
            P = Q[fresh]
            loss,a,b,rss = profile(P,structure(P))
            k = loss.argmin()
            if loss[k]<best:
                best,path = loss[k],P[k]
    score = float((null-best)/(m/8)**cfg['power'])
    assert np.isfinite(score) and path.any()
    return score,path.astype(int).tolist()


class APDSHSMMDecoder:
    """Reusable JSON decoder. Indices count spans before a transition."""
    def __init__(self, weights_path=WEIGHTS):
        data = json.loads(Path(weights_path).read_text(encoding="utf-8"))
        self.config = data["locked_v2_1_clean_config"]
        self.calibration = data["calibration"]
        self.fusion = _Fusion(data)
        self.evidence = _Evidence(data, self.config["blend"])

    def decode(self, span_features, calibration="conformal"):
        """Return the best non-null path and the thresholded mask separately."""
        if calibration not in self.calibration:
            raise ValueError("calibration must be conformal or ltt")
        x = np.asarray(span_features)
        if (x.ndim != 2 or x.shape[1] != 11 or not 1 <= len(x) <= 256
                or x.dtype.kind not in "iuf" or not np.isfinite(x).all()):
            raise ValueError("Expected a finite numeric [m, 11] matrix with 1–256 spans")
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            z = self.fusion.transform(x.astype(float, copy=False))
            score, path = _decode(self.evidence.prepare(z), self.config)
        q = self.calibration[calibration]["q"]
        alarm = score > q
        mask = path.copy() if alarm else [0] * len(path)
        return dict(model="AP-DS-LTT" if calibration == "ltt" else "AP-DS-HSMM",
                    calibration=calibration, q=q, T=score, alarm=alarm, path=path,
                    mask=mask, transitions=[i for i in range(1, len(mask)) if mask[i] != mask[i-1]],
                    search="exhaustive" if len(path) <= 11 else "coordinate-viterbi")


@lru_cache(maxsize=1)
def _default():
    return APDSHSMMDecoder()


def decode_dualstream_features(span_features, calibration="conformal"):
    return _default().decode(span_features, calibration)


def extract_dualstream_span_features(spans, **options):
    """Experimental raw-text adapter. Requires the optional local Qwen pair."""
    from ._qwen import extract
    return extract(spans, **options)


extract_dualstream_features_qwen = extract_dualstream_span_features


def decode_dualstream_document(document=None, calibration="conformal", *,
                               span_features=None, file_path=None, spans=None, text=None):
    """Accept a matrix, a JSON object/path, or explicit raw spans/text."""
    if sum(v is not None for v in (document, span_features, file_path, spans, text)) != 1:
        raise ValueError("Supply exactly one of span_features, file_path, spans or text")
    if isinstance(document, (str, Path)):
        file_path = document
    if file_path is not None:
        document = json.loads(Path(file_path).read_text(encoding="utf-8-sig"))
        if not isinstance(document, (dict, list)):
            raise ValueError("Expected a JSON object or matrix")
    if isinstance(document, dict):
        keys = [k for k in ("span_features", "X", "spans", "text") if k in document]
        if len(keys) != 1:
            raise ValueError("Expected one input field in JSON")
        key = keys[0]
        return decode_dualstream_document(calibration=calibration,
                                          **{"span_features" if key == "X" else key: document[key]})
    if document is not None:
        span_features = document
    if span_features is not None:
        return decode_dualstream_features(span_features, calibration)
    if text is not None:
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        spans = [s.strip() for s in text.splitlines() if s.strip()]
    result = decode_dualstream_features(extract_dualstream_span_features(spans), calibration)
    result["warning"] = ("Experimental HoloCadence-1D syntax proxy. Frozen benchmark "
                         "calibration guarantees do not apply to raw text.")
    return result


def run_file(source, calibration, target=None):
    from .cli import output
    source = Path(source)
    if source.suffix.lower() == ".txt":
        result = decode_dualstream_document(text=source.read_text(encoding="utf-8-sig"),
                                            calibration=calibration)
    else:
        result = decode_dualstream_document(file_path=source, calibration=calibration)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if target:
        output(target, (source,)).write_text(payload + "\n", encoding="utf-8")
    else:
        print(payload)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="JSON features or UTF-8 .txt (one span per line)")
    parser.add_argument("--calibration", choices=["conformal", "ltt"], default="conformal")
    parser.add_argument("--json-out")
    args = parser.parse_args(argv)
    try:
        return run_file(args.input, args.calibration, args.json_out)
    except (OSError, ValueError, RuntimeError, FloatingPointError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
