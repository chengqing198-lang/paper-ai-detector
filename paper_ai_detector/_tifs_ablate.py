from .ap_ds_hsmm import np, seeds, structure, viterbi
def ablate(item,cfg,mode):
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
        bad = (a>b) & (mode!='midpoint')
        a[bad] = b[bad] = (total+lam*centers.sum())/(mass+2*lam)
        if mode=='midpoint':
            a=np.minimum(a,centers.mean())
            b=np.maximum(b,centers.mean())
        rss = (base+d0*a*a+d1*b*b-2*(u0*a+u1*b)).clip(nu)
        penalty = changes@beta+duration*single
        penalty += cfg['whole']*(P.sum(1)==m)
        return (.5*rss if mode=='linear' else factor*np.log(rss))+penalty,a,b,rss

    P,S = seeds(m)
    loss,a,b,rss = profile(P,S)
    k = 1+loss[1:].argmin()
    best,path,null = loss[k],P[k],loss[0]
    if m>11:
        seen = set()
        for it in range(12):
            # All starts receive a variance and center update, then a DP.
            x = (np.full_like(rss,.5) if mode=='linear' else factor/rss)[:,None]*(b-a)[:,None]*(2*v-a[:,None]-b[:,None])*w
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


