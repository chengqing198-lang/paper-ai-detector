"""Run from a source checkout with python -m paper_ai_detector.reproduce_tifs_benchmark."""
import argparse
import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from .ap_ds_hsmm import APDSHSMMDecoder, _decode
from ._tifs_sse import rwcp, segment
from ._tifs_ablate import ablate
from ._tifs_huber import huber

BASE = Path(__file__).resolve().parents[1]/'benchmarks/ap_ds_hsmm_tifs_7120'
SETS = ['raid_'+x+'_test' for x in ('indomain','adversarial','ood_generator','ood_domain')]+['mage_wild_test','seqxgpt_native_test']


def read(base, name):
    with gzip.open(base/(name+'.jsonl.gz')) as f:
        yield from map(json.loads, f)


def load(base=BASE):
    docs = list(read(base,'documents_anonymized'))
    assert len(docs)==7120 and sum(d['is_cal_final_240'] for d in docs)==240
    groups = {}
    for i,(d,x) in enumerate(zip(docs,read(base,'span_scores'),strict=True)):
        assert i==d['id']==x['id'] and 'prompts' not in d
        assert type(d['is_cal_final_240']) is bool
        assert d['prompt_count']==len(d['prompt_char_lens']) and set(d['prompt_char_lens']) <= {64}
        key = 'reserved' if d['is_cal_final_240'] else d['split']
        for r in d['roots']:
            assert re.fullmatch('root_[0-9a-f]{16}',r) and groups.setdefault(r,key)==key
        d['E'] = np.asarray(x['emissions'])
        d['X'] = np.column_stack([d['E'][:,0],x['lm']])
        assert d['X'].shape==(len(d['y_mask']),11) and np.isfinite(d['X']).all()
    return docs, {p['id']:p for p in read(base,'reference_predictions')}


def prepare(docs):
    model = APDSHSMMDecoder()
    for i in range(0,len(docs),250):
        batch = docs[i:i+250]
        z = model.fusion.transform(np.vstack([d['X'] for d in batch]))
        for d,u in zip(batch,np.split(z,np.cumsum([len(d['X']) for d in batch])[:-1])):
            d['ap'] = model.evidence.prepare(u)
    return model


def gate(pred, q):
    return [(t,y if t>q else [0]*len(y)) for t,y in pred]


def parity(docs, ref):
    test = [d for d in docs if d['split'] in SETS]
    assert len(test)==len(ref)==5320
    model = prepare(test)
    raw = [_decode(d['ap'],model.config) for d in test]
    return check(test,ref,raw,[model.calibration[k]['q'] for k in ('conformal','ltt')])


def check(test,ref,raw,qs):
    result = {}
    for i,q in enumerate(qs,9):
        result[str(i)] = sum(y!=ref[d['id']][str(i)][1] for d,(_,y) in zip(test,gate(raw,q)))
    assert not any(result.values()),result
    return result


def cuts(y):
    return [i for i in range(1,len(y)) if y[i]!=y[i-1]]


def counts(y,z):
    a,b = cuts(y),cuts(z)
    same = set(a)&set(b)
    j = tp = 0
    for i in a:
        while j<len(b) and b[j]<i-1:
            j += 1
        if j<len(b) and b[j]<=i+1:
            j += 1
            tp += 1
    return [[len(same),len(a)+len(b)],[tp,len(a)+len(b)],
            [sum(i*j for i,j in zip(y,z)),sum(y)+sum(z)],
            [sum(y[i]==z[i] for i in same),len(a)+len(b)]]


def ratio(x):
    return 2*x[...,0]/np.maximum(1,x[...,1])


def metrics(ds,pp):
    mix = [(d['y_mask'],z) for d,(_,z) in zip(ds,pp) if any(d['y_mask'])]
    rows = np.array([counts(y,z) for y,z in mix])
    exact,tol,span,signed = ratio(rows.sum(0)) if mix else [None]*4
    null = np.array([t for d,(t,_) in zip(ds,pp) if not any(d['y_mask'])])
    pos = np.array([t for d,(t,_) in zip(ds,pp) if any(d['y_mask'])])
    auc = ((pos[:,None]>null).mean()+.5*(pos[:,None]==null).mean()) if len(pos)*len(null) else None
    err = np.array([abs(d['true_K']-len(cuts(z))) for d,(_,z) in zip(ds,pp)])
    alarms = sum(any(y) for d,(_,y) in zip(ds,pp) if not any(d['y_mask']))
    return dict(n=len(ds),human=len(null),alarms=alarms,fpr=alarms/len(null) if len(null) else None,
                exact=exact,tol1=tol,span=span,signed=signed,auc=auc,k_acc=(err==0).mean(),mae=err.mean())


def shams(test):
    rng = np.random.default_rng(1871)
    pools = defaultdict(list)
    templates = defaultdict(list)
    for d in test:
        if d['split']==SETS[-1]:
            continue
        y,r = d['y_mask'],d['roots']
        if any(y):
            templates[d['true_K']].append(d)
        for j in range(len(y)):
            if y[j]==0 and any(y):
                continue
            for k in range(j+1,len(y)+1):
                if r[k-1]!=r[j] or y[k-1]!=y[j]:
                    break
                pools[y[j],k-j].append((d,j,k))
    out = []
    for k in range(1,6):
        ids = rng.choice(len(templates[k]),200,replace=False)
        for idx in ids:
            t = templates[k][idx]
            lengths = np.diff([0]+cuts(t['y_mask'])+[len(t['y_mask'])])
            for label in (0,1):
                pieces,roots = [],set()
                for m in lengths:
                    pool = pools[label,m]
                    for _ in range(1000):
                        d,a,b = pool[rng.integers(len(pool))]
                        if d['roots'][a] not in roots:
                            break
                    else:
                        raise ValueError('No distinct donor')
                    roots.add(d['roots'][a])
                    pieces.append((d,a,b))
                out.append(dict(kind='MM' if label else 'HH',template=t['id'],
                                joins=cuts(t['y_mask']),donors=[[d['id'],a,b] for d,a,b in pieces],
                                **{key:np.vstack([d[key][a:b] for d,a,b in pieces]) for key in ('X','E')}))
    return out


def matched_donors(test, pooled):
    """Replay the same templates. Within each label, longer windows have nested eligible root sets."""
    rng = np.random.default_rng(1872)
    pools = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    by_id = {d['id']: d for d in test}
    for d in test:
        if d['split'] not in SETS[:-1]:
            continue
        y, roots = d['y_mask'], d['roots']
        label = int(any(y))
        cell = (label, d['domain'], d['generator'], d['split'], d['attack'])
        for a, value in enumerate(y):
            if value != label:
                continue
            for b in range(a+1, len(y)+1):
                if y[b-1]!=label or roots[b-1]!=roots[a]:
                    break
                pools[cell][b-a][roots[a]].append((d,a,b))
    out = []
    for row in pooled:
        lengths = [b-a for _,a,b in row['donors']]
        order = sorted(range(len(lengths)),key=lengths.__getitem__,reverse=True)
        eligible = [c for c,pool in pools.items() if c[0]==int(row['kind']=='MM')
                    and all(len(pool[lengths[j]])>i for i,j in enumerate(order))]
        if not eligible:
            raise ValueError(f"No cell fits template {row['template']}")
        cell = eligible[rng.integers(len(eligible))]
        pieces, used = [None]*len(order), set()
        for j in order:
            windows = pools[cell][lengths[j]]
            choices = [r for r in windows if r not in used]
            root = choices[rng.integers(len(choices))]
            used.add(root)
            options = windows[root]
            pieces[j] = options[rng.integers(len(options))]
        assert row['joins']==by_id[row['template']]['boundaries']
        out.append(dict(kind=row['kind'], template=row['template'], joins=row['joins'],
                        donors=[[d['id'],a,b] for d,a,b in pieces],
                        X=np.vstack([d['X'][a:b] for d,a,b in pieces])))
    return out


def sham_diagnostics(test, pooled, pred, genuine, q, cfg, out):
    within = matched_donors(test, pooled)
    prepare(within)
    pp = gate(decode(within,'R9',.25,cfg),q)
    save(out,'donors_matched',[dict(**{k:d[k] for k in ('kind','template','joins','donors')},
                                    mask=y) for d,(_,y) in zip(within,pp)])
    by_id = {d['id']: d for d in test}
    strata = defaultdict(Counter)
    summary = []
    for design,docs,preds in [('pooled',pooled,pred),('matched',within,pp)]:
        for kind in ('HH','MM'):
            rows = [(d,cuts(y),any(y)) for d,(_,y) in zip(docs,preds,strict=True) if d['kind']==kind]
            total = Counter()
            for d,marked,alarm in rows:
                donors = [by_id[i] for i,_,_ in d['donors']]
                total.update(alarms=int(alarm),with_cut=int(bool(marked)),predicted=len(marked),multi_domain=int(len({x['domain'] for x in donors})>1))
                for j,x,z in zip(d['joins'],donors,donors[1:]):
                    diff = {k:int(x[k]!=z[k]) for k in ('domain','generator','split','attack')}
                    assert design=='pooled' or not any(diff.values())
                    hit = int(j in marked)
                    total.update(joins=1,hits=hit,**diff)
                    strata[design,kind,diff['domain'],diff['generator']].update(joins=1,hits=hit)
            summary.append(dict(design=design,kind=kind,n=len(rows),**total,hit_rate=total['hits']/total['joins']))
    for d in test:
        if d['split']==SETS[-1] or not any(d['y_mask']):
            continue
        y = d['y_mask']
        marked = cuts(genuine[d['id']][1])
        for j in cuts(d['roots']):
            if y[j]==y[j-1]:
                strata['in_mixture','MM' if y[j] else 'HH',0,0].update(joins=1,hits=int(j in marked))
    save(out,'sham_matched',[r for r in summary if r['design']=='matched'])
    save(out,'sham_breakdown',summary)
    save(out,'sham_strata',[dict(design=mode,kind=k,cross_domain=i,cross_generator=j,
                                 **v,hit_rate=v['hits']/v['joins']) for (mode,k,i,j),v in sorted(strata.items())])


def recurrent(train,ds):
    val = np.concatenate([d['E'][:,3] for d in train])
    y = np.concatenate([d['y_mask'] for d in train])
    centers = np.array([val[y==j].mean() for j in (0,1)])
    var = np.mean([max(.05,val[y==j].var()) for j in (0,1)])
    length = np.median(np.concatenate([d['X'][:,5] for d in train]))
    def weight(d):
        p = np.exp(-abs(d['E'][:,3]))
        return (d['X'][:,5]/length).clip(.2,4)/(var+p/(1+p)**2)
    norm = np.concatenate(list(map(weight,train))).mean()
    for d in ds:
        d['lm'] = d['E'][:,3],weight(d)/norm,centers
        v,w,_,c = d['ap']
        d['dual'] = v,w,c


def decode(ds,kind,beta,cfg):
    if kind.endswith('Huber'):
        return huber([d[kind.split()[0]][:2] for d in ds],beta)
    def one(d):
        if kind.endswith('SSE'):
            t,y = rwcp(*d[kind.split()[0]],beta)
        elif kind=='R6':
            t,y = segment(d['E'][:,5],np.full(len(d['E']),.5))
        elif kind in ('linear','midpoint'):
            return ablate(d['ap'],cfg,kind)
        else:
            return _decode(d['ap'],dict(cfg,switch=beta,edge=0 if kind=='constant' else cfg['edge']))
        return t/np.sqrt(len(y)),y
    return list(map(one,ds))


def save(out,key,rows):
    (out/(key+'.json')).write_text(json.dumps(rows,indent=2,allow_nan=False,default=float),encoding='utf8')
    if isinstance(rows,list) and rows:
        with (out/(key+'.csv')).open('w',newline='',encoding='utf8') as f:
            w = csv.DictWriter(f,list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def fit(dev,kind,cfg,records):
    grid = [.5,1.,2.,4.] if kind.endswith('SSE') else [1.,2.,4.,8.] if kind.endswith('Huber') else [.125,.25,.5,1.]
    rows = []
    for b in grid:
        pp = decode(dev,kind,b,cfg)
        q = sorted(t for t,y in pp[:160])[152]
        m = metrics(dev,gate(pp,q))
        acc = np.mean([np.mean(np.array(y)==d['y_mask']) for d,(_,y) in zip(dev[160:],pp[160:])])
        rows.append(dict(method=kind,beta=b,q=q,accuracy=acc,exact=m['exact'],span=m['span'],
                         common=.6*m['exact']+.4*m['span']))
    records.extend(rows)
    return [max(rows,key=lambda a:a[k])['beta'] for k in ('accuracy','common')]


def components(ds):
    parent = list(range(len(ds)))
    def find(i):
        while i!=parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    seen = {}
    for i,d in enumerate(ds):
        for key in d['roots']:
            parent[find(i)] = find(seen.setdefault(key,i))
    return [find(i) for i in range(len(ds))]


def diagnostics(test,ref,results,out):
    table,intervals,position,leave,direction = [],[],[],[],[]
    for i in range(1,11):
        rows = []
        for suite in SETS:
            ds = [d for d in test if d['split']==suite]
            pp = [(results['R9' if i==9 else 'R10'][d['id']] if i>=9 else ref[d['id']][str(i)]) for d in ds]
            rows.append(metrics(ds,pp))
            for sign in (0,1):
                tp = actual = predicted = 0
                for d,(_,z) in zip(ds,pp):
                    y = d['y_mask']
                    if not any(y):
                        continue
                    a,b = [{j for j in cuts(x) if x[j]==sign} for x in (y,z)]
                    tp += len(a&b)
                    actual += len(a)
                    predicted += len(b)
                direction.append(dict(model=i,suite=suite,to_machine=sign,tp=tp,actual=actual,predicted=predicted,
                                      f1=2*tp/max(1,actual+predicted),combined=rows[-1]['signed']))
        alarm = sum(x['alarms'] for x in rows)
        table.append(dict(model='R4a' if i==4 else 'R'+str(i),alarms=alarm,fpr=alarm/2140,
                     **{k:np.mean([x[k] for x in rows]) for k in ['exact','tol1','span','auc','k_acc','mae']}))
    for suite in SETS:
        ds = [d for d in test if d['split']==suite and any(d['y_mask'])]
        data = np.array([[counts(d['y_mask'],ref[d['id']][str(i)][1])[:3] for i in (9,4)] for d in ds])
        for kind,groups,draws,seed in [('cluster',[d['cluster'] for d in ds],10000,871),('component',components(ds),2000,1871)]:
            codes,index = np.unique(groups,return_inverse=True)
            sums = np.zeros((len(codes),2,3,2))
            np.add.at(sums,index,data)
            ix = np.random.default_rng(seed).integers(len(codes),size=(draws,len(codes)))
            if kind=='cluster':
                pair = np.diff(-ratio(sums),axis=1)[:,0]
                boot = pair[ix].mean(1)
                delta = pair.mean(0)
            else:
                # Component resampling with pooled sufficient statistics.
                weights = np.stack([np.bincount(a,minlength=len(codes)) for a in ix])
                b = ratio((weights@sums.reshape(len(codes),-1)).reshape(draws,2,3,2))
                boot = b[:,0]-b[:,1]
                delta = -np.diff(ratio(sums.sum(0)),axis=0)[0]
            for j,key in enumerate(('exact','tol1','span')):
                lo,hi = np.quantile(boot[:,j],[.025,.975])
                intervals.append(dict(suite=suite,unit=kind,n=len(codes),largest=max(Counter(groups).values()),
                                      endpoint=key,draws=draws,delta=delta[j],lo=lo,hi=hi))
        for field in ('domain','generator'):
            for a in sorted({d[field] for d in ds}):
                sub = data[[d[field]!=a for d in ds]]
                if len(sub):
                    diff = ratio(sub.sum(0))
                    leave.append(dict(suite=suite,field=field,omitted=a,n=len(sub),exact=diff[0,0]-diff[1,0]))
    native = [d for d in test if d['split']==SETS[-1]]
    hist = Counter(j for d in native for j in cuts(d['y_mask']))
    save(out,'positions',dict(histogram=hist,first_three=sum(hist[i] for i in range(1,4))/sum(hist.values())))
    for model in (0,9,3):
        for k in (1,2,3):
            pp = []
            for d in native:
                n = len(d['y_mask'])
                fire = not model or any(ref[d['id']][str(model)][1])
                pp.append((int(fire),[int(fire and j>=min(k,n-1)) for j in range(n)]))
            position.append(dict(gate=model,k=k,**metrics(native,pp)))
    for key,rows in [('table_II',table),('bootstrap',intervals),('leave_one_out',leave),
                     ('fixed_cut',position),('direction',direction)]:
        save(out,key,rows)


def run(base,out):
    docs,ref = load(base)
    train,tune,val,cal,test = [[d for d in docs if f(d)] for f in (
        lambda d:d['split']=='train',lambda d:d['split']=='cal' and not d['is_cal_final_240'],
        lambda d:d['split']=='val',lambda d:d['is_cal_final_240'],lambda d:d['split'] in SETS)]
    assert list(map(len,[train,tune,val,cal,test]))==[1200,160,200,240,5320]
    sham = shams(test)
    save(out,'donors',[{k:d[k] for k in ('kind','template','joins','donors')} for d in sham])
    allrows = tune+val+cal+test+sham
    model = prepare(allrows)
    recurrent(train,allrows)
    cfg = model.config
    tuning,summary,controls,results = [],[],[],{}
    ungated = []
    for kind in ['lm SSE','dual SSE','R9','midpoint','linear','constant','R6','lm Huber','dual Huber']:
        print('Processing',kind,flush=True)
        if kind in ('R6','midpoint','linear','constant'):
            pairs = [(kind,.25 if kind!='R6' else .5)]
        else:
            acc,common = fit(tune+val,kind,cfg,tuning)
            pairs = [(kind,acc if kind.endswith('SSE') else .25 if kind=='R9' else common),
                     (kind+' common',common)]
        cache = {}
        for name,b in pairs:
            if b not in cache:
                cache[b] = decode(cal+test+sham,kind,b,cfg)
            pp = cache[b]
            if name.endswith('Huber'):
                for s in SETS:
                    twins = [(d,p) for d,p in zip(test,pp[240:]) if d['split']==s and any(d['y_mask'])]
                    ungated.append(dict(method=name,suite=s,**metrics(*zip(*twins))))
                save(out,'huber_before_alarm',ungated)
            thresholds = sorted(t for t,y in pp[:240])
            if name=='R9':
                save(out,'mask_parity',check(test,ref,pp[240:5560],[thresholds[228],thresholds[233]]))
            for method,rank in ([(name,229),('R10',234)] if name=='R9' else [(name,229)]):
                q = thresholds[rank-1]
                pred = gate(pp,q)
                results[method] = {d['id']:p for d,p in zip(cal+test,pred)}
                if method=='R9':
                    sham_diagnostics(test,sham,pred[5560:],results[method],q,cfg,out)
                rows = []
                for s in SETS+['reserved']:
                    ds = cal if s=='reserved' else [d for d in test if d['split']==s]
                    rows.append(dict(method=method,suite=s,beta=b,q=q,rank=rank,
                                     **metrics(ds,[results[method][d['id']] for d in ds])))
                summary.extend(rows)
                print(method,b,q,np.mean([r['exact'] for r in rows[:6]]),sum(r['alarms'] for r in rows[:5]),rows[5]['alarms'],flush=True)
                for group in ('HH','MM','genuine'):
                    pairs2 = [(d['joins'],p[1]) for d,p in zip(sham,pred[5560:]) if d['kind']==group]
                    if group=='genuine':
                        pairs2 = [(cuts(d['y_mask']),results[method][d['id']][1]) for d in test if any(d['y_mask']) and d['split']!=SETS[-1]]
                    hits = sum(len(set(a)&set(cuts(y))) for a,y in pairs2)
                    boundaries = sum(len(cuts(y)) for a,y in pairs2)
                    joins = sum(len(a) for a,y in pairs2)
                    controls.append(dict(method=method,group=group,n=len(pairs2),alarms=sum(any(y) for a,y in pairs2),
                        with_cut=sum(bool(cuts(y)) for a,y in pairs2),predicted=boundaries,hits=hits,joins=joins,
                        hit_rate=hits/joins,false_discovery=(boundaries-(hits if group=='genuine' else 0))/max(1,boundaries)))
        save(out,'matched',summary)
        save(out,'sham',controls)
        save(out,'tuning',tuning)
    diagnostics(test,ref,results,out)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=BASE)
    parser.add_argument('--out',type=Path,default=Path('tifs_results'))
    parser.add_argument('--parity-only',action='store_true')
    args = parser.parse_args()
    if args.parity_only:
        print(parity(*load(args.data)))
    else:
        args.out.mkdir(parents=True,exist_ok=True)
        run(args.data,args.out)
