import numpy as np
import math
from functools import lru_cache
def segment(v,beta,duration=False):
    """Exact best non-null path. Human-only prefix is a separate state."""
    m = len(v)
    prefix = np.r_[0,v.cumsum()].tolist()
    dp = [[-math.inf,-math.inf] for _ in range(m+1)]
    back = [[None,None] for _ in dp]
    def prior(n):
        return -.65 if duration and n==1 else 0.
    for j in range(1,m+1):
        dp[j][1] = prefix[j]+prior(j)
        back[j][1] = (0,0)
        for i in range(1,j):
            switch = float(beta[i])
            cost = prior(j-i)-switch
            h = dp[i][1]+cost
            if h>dp[j][0]:
                dp[j][0],back[j][0] = h,(i,1)
            a = max(dp[i][0],prior(i))+cost+prefix[j]-prefix[i]
            if a>dp[j][1]:
                dp[j][1],back[j][1] = a,(i,0 if dp[i][0]>prior(i) else -1)
    state = int(dp[m][1]>dp[m][0])
    gain = dp[m][state]-prior(m)
    path = [0]*m
    j = m
    while j and state!=-1:
        i,prev = back[j][state]
        path[i:j] = [state]*(j-i)
        j,state = i,prev
    return gain,path


def viterbi(v,b):
    # Expanded CRF states: null, ends in machine, human after machine.
    cost = [0.,float(v[0]),-math.inf]
    trace = []
    for x in v[1:]:
        cand = [cost[0]-b,cost[1],cost[2]-b]
        j = max(range(3),key=cand.__getitem__)
        k = 1 if cost[1]-b>cost[2] else 2
        trace.append([0,j,k])
        cost = [0.,cand[j]+float(x),max(cost[1]-b,cost[2])]
    k = 1 if cost[1]>cost[2] else 2
    gain,path = cost[k],[int(k==1)]
    for tr in reversed(trace):
        k = tr[k]
        path.append(int(k==1))
    return gain,path[::-1]


@lru_cache(None)
def binary_paths(n):
    return ((np.arange(2**n)[:,None]>>np.arange(n))&1).astype(float)


def rwcp(v,w,centers,b):
    # Regularized weighted profile SSE with two shared global centers.
    n = len(v)
    def contrast(c):
        return w*((v-c[0])**2-(v-c[1])**2)
    if n<=10:
        paths = binary_paths(n)
    else:
        # Native long sequences: coordinate minimization, no oracle K.
        candidates = [[0]*n,[1]*n]
        c = centers.copy()
        for _ in range(12):
            _,path = viterbi(contrast(c),b)
            if path in candidates:
                break
            candidates.append(path)
            match = np.array(path)[:,None]==np.arange(2)
            c = (2*centers+(match*(w*v)[:,None]).sum(0))/(2+(match*w[:,None]).sum(0))
        paths = np.array(candidates,float)
    loss = b*np.abs(np.diff(paths,axis=1)).sum(1)
    for label in (0,1):
        weights = (paths==label)*w
        den = weights.sum(1)+2
        num = (weights*v).sum(1)+2*centers[label]
        mu = (num/den)
        mid = centers.mean()
        mu = np.maximum(mid,mu) if label else np.minimum(mid,mu)
        loss += den*mu**2-2*mu*num
    k = 1+loss[1:].argmin()
    return loss[0]-loss[k],paths[k].astype(int).tolist()


