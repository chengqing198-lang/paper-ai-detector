"""Tian et al., arXiv:2609.36888v1, Eq. 6 and Appendix B.3.
Batched bisection and conditional path search. Padding has zero mass.
The document alarm is a separate benchmark adaptation.
"""
import numpy as np


def standardize(y, proxy):
    w = np.sqrt(proxy)
    w = np.clip(w / w.mean(), .05, 10.)
    d = np.diff(y) / np.sqrt(1/w[:-1] + 1/w[1:])
    def mad(x):
        return np.median(abs(x - np.median(x))) / .67448975
    scale = max(mad(d), .05*mad(y), 1e-6*np.ptp(y)) if np.ptp(y) else 1.
    return (y - np.median(y))/scale, np.sqrt(w)


def rho(r):
    a = abs(r)
    return .5*(a*a - np.maximum(a-1.5, 0)**2)


def path_step(y, w, mu, sig, penalty, valid):
    costs = rho(w[:, :, None]*(y[:, :, None]-mu[:, None, :])/sig[:, None, None])
    cost = costs[:, 0].copy()
    decisions = []
    for col in costs.transpose(1, 0, 2)[1:]:
        flip = cost[:, ::-1]+penalty
        decisions.append(flip < cost)
        cost = np.minimum(cost, flip)+col
    z = np.zeros(y.shape, int)
    z[:, -1] = cost[:, 1] < cost[:, 0]
    ind = np.arange(len(z))
    for j in reversed(range(len(decisions))):
        state = z[:, j+1]
        z[:, j] = state ^ decisions[j][ind, state]
    return z


def solve(y, w, n, mu, sig, penalty):
    valid = w > 0
    count = len(mu)
    best = np.full(count, np.inf)
    paths = np.zeros_like(y, dtype=int)
    idx = np.arange(count)
    prev = best.copy()
    for _ in range(50):
        z = np.zeros_like(y, int) if mu.shape[1]==1 else path_step(y, w, mu, sig, penalty, valid)
        for s in range(mu.shape[1]):
            group = valid & (z == s)
            used = group.any(1)
            lo = np.where(group, y, np.inf).min(1)
            hi = np.where(group, y, -np.inf).max(1)
            lo[~used] = hi[~used] = mu[~used, s]
            for _ in range(64):
                if (hi-lo).max() <= 1e-8:
                    break
                mid = (hi+lo)*.5
                psi = (w*(y-mid[:, None])/sig[:, None]).clip(-1.5, 1.5)
                right = (psi*w*group).sum(1) > 0
                lo = np.where(right, mid, lo)
                hi = np.where(right, hi, mid)
            mu[:, s] = (lo+hi)*.5
        num = abs(w*(y-np.take_along_axis(mu, z, axis=1)))
        lo = np.full(len(z), .25)
        hi = np.maximum(lo, num.max(1))
        at_floor = (np.minimum(4*num, 1.5)*(4*num)).sum(1) <= n
        hi[at_floor] = .25
        for _ in range(64):
            if (hi-lo).max() <= 1e-8:
                break
            mid = (lo+hi)*.5
            r = num/mid[:, None]
            right = (np.minimum(r, 1.5)*r).sum(1) > n
            lo = np.where(right, mid, lo)
            hi = np.where(right, hi, mid)
        sig = (lo+hi)*.5
        changes = abs(np.diff(z, axis=1)).sum(1)
        obj = rho(num/sig[:, None]).sum(1) + n*np.log(sig) + penalty*changes
        win = (obj < best[idx]) | ((obj == best[idx]) & (changes < abs(np.diff(paths[idx], axis=1)).sum(1)))
        best[idx[win]] = obj[win]
        paths[idx[win]] = (z ^ (mu[:, :1] > mu[:, -1:]))[win]
        keep = abs(prev-obj) >= 1e-8*(1+abs(obj))
        if not keep.any():
            break
        prev = obj[keep]
        y,w,n,mu,sig,valid,idx = [a[keep] for a in (y,w,n,mu,sig,valid,idx)]
    return best, paths


def huber(items, penalty):
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    answers = [None]*len(order)
    for first in range(0, len(order), 300):
        ids = order[first:first+300]
        n = np.array([len(items[i][0]) for i in ids])
        y = np.zeros((len(ids), max(n)))
        w = np.zeros_like(y)
        starts = []
        for j,i in enumerate(ids):
            x, weights = standardize(*items[i])
            y[j,:len(x)], w[j,:len(x)] = x,weights
            starts.extend(np.quantile(x, [.05,.95,.20,.80,.35,.65]).reshape(3,2).repeat(2,0))
        null,_ = solve(y,w,n,np.zeros((len(n),1)),np.ones(len(n)),0.)
        vals,paths = solve(y.repeat(6,0),w.repeat(6,0),n.repeat(6),np.array(starts),
                           np.tile([1.,.25],3*len(n)),penalty)
        for j,i in enumerate(ids):
            k = min(range(6*j,6*j+6),key=lambda k:(vals[k],abs(np.diff(paths[k])).sum()))
            # Reward only transitions. A constant path carries no localization evidence.
            z = paths[k,:n[j]]
            gain = max(0.,null[j]-vals[k]) if np.ptp(z) else 0.
            answers[i] = (gain/np.sqrt(n[j]),z.tolist())
    return answers

