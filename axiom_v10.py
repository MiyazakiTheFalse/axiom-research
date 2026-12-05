"""Synthetic streaming binary classification; no cryptographic tasks.
Predict first, then receive labels and update for the next batch.
Cost is number of optional sensor blocks acquired + one mandatory core.
"""
import csv, time, argparse
from pathlib import Path
import numpy as np

ENV=('stable','recurring','rapid','gradual','hidden_shift')
METHODS=('core','dense','static_selected','periodic_8','periodic_16','axiom_adaptive')
B=120; N=96; D=8; PRICE=.006

def data(seed,env):
    rng=np.random.default_rng(seed)
    y=rng.choice([-1.,1.],(B,N)); eps=rng.normal(size=(B,N,D+1))
    mu=np.zeros((B,D)); mu[:,0:2]=.85
    for t in range(B):
        if env=='recurring' and (t//30)%2: mu[t]=np.roll(mu[t],2)
        if env=='rapid': mu[t]=np.roll(mu[t],2*((t//10)%4))
        if env=='gradual':
            f=t/(B-1); mu[t,:2]=.85*(1-f); mu[t,4:6]=.85*f
        if env=='hidden_shift' and t>=60:
            mu[t,:2]=-.55; mu[t,6:8]=1.2
    # Irrelevant blocks have noise, not zero acquisition cost. Core is always available.
    x=eps[:,:,1:]+y[:,:,None]*mu[:,None,:]
    core=.95*y+eps[:,:,0]
    if env=='hidden_shift': core[60:]=.95*y[60:]+eps[60:,:,0] # unchanged core
    return core,x,y

def loss(s,y): return (s*y<=0).astype(float)

def run(seed,env,method):
    core,x,y=data(seed,env)
    mask=np.zeros(D,dtype=bool); mask[:2]=True
    if method=='core': mask[:]=False
    if method=='dense': mask[:]=True
    audit_count=0; switches=0; total_err=0.; cost=0.; utility=0.; lag_err=0.; trace=[]
    ref=None; recent=None; interval=8; next_audit=0
    rng=np.random.default_rng(seed+80000)
    t0=time.perf_counter()
    for t in range(B):
        # Audit decision before current labels. Full audits count all acquired blocks.
        audit=(method=='periodic_8' and t%8==0) or (method=='periodic_16' and t%16==0) or (method=='axiom_adaptive' and t>=next_audit)
        old=mask.copy(); selected=np.flatnonzero(old)
        observed=x[t] if audit else x[t][:,selected]
        active=observed[:,selected] if audit else observed
        s=core[t]+active.sum(axis=1); e=loss(s,y[t]); er=e.mean()
        c=1+(D if audit else len(selected)); cost+=c*N; total_err+=e.sum(); utility+=(er+PRICE*c)*N
        if t>=60: lag_err+=e.sum()
        # Feedback is now available. Counterfactual effects use only acquired data.
        recent=er if recent is None else .72*recent+.28*er
        if audit:
            audit_count+=1
            effects=np.array([(loss(s+(-1 if old[j] else 1)*observed[:,j],y[t])-e).mean()+(-PRICE if old[j] else PRICE) for j in range(D)])
            # Greedy single best toggle; paired differences of 0-1 errors + cost.
            j=int(effects.argmin()); threshold=.012 if method=='axiom_adaptive' else .012
            if effects[j]<-threshold:
                mask[j]=not mask[j]; switches+=1
            if method=='axiom_adaptive':
                # If an audit changed the architecture, revisit soon; otherwise back off.
                interval=4 if not np.array_equal(old,mask) else min(24,interval*2)
                next_audit=t+interval; ref=recent
        elif method=='axiom_adaptive' and ref is not None:
            # Error-triggered wake-up uses only past feedback; cannot see hidden blocks.
            if recent>ref+.045: next_audit=min(next_audit,t+1)
        trace.append((t,er,c,int(audit),int(mask.sum())))
    elapsed=(time.perf_counter()-t0)/(B*N)*1e6
    return dict(seed=seed,env=env,method=method,accuracy=1-total_err/(B*N),cost=cost/(B*N),objective=utility/(B*N),us_per_sample=elapsed,audits=audit_count,toggles=switches,second_half_accuracy=1-lag_err/(60*N)),trace

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--out',default=str(Path(__file__).parent)); ap.add_argument('--seeds',type=int,default=12); a=ap.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]; traces=[]
    for seed in range(100,100+a.seeds):
        for env in ENV:
            # Randomise order to reduce systematic warm-up/timing effects.
            for method in np.random.default_rng(seed+len(env)).permutation(METHODS):
                r,tr=run(seed,env,method); rows.append(r)
                traces.extend((seed,env,method,*v) for v in tr)
    with (out/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (out/'traces.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['seed','env','method','batch','error','cost','audit','active_after_feedback']); w.writerows(traces)
    # Determinism check (timing excluded).
    for env in ENV:
        r1,t1=run(100,env,'axiom_adaptive'); r2,t2=run(100,env,'axiom_adaptive')
        assert t1==t2 and all(r1[k]==r2[k] for k in r1 if k!='us_per_sample')
    print(f'{len(rows)} runs, {len(rows)*B*N:,} predictions; deterministic replay checks passed')

if __name__=='__main__': main()
