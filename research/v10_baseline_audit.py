"""Exploratory challenge to the archived v1.0 classifier; not a held-out test.

Run from the repository root: python research/v10_baseline_audit.py
Uses the original v1.0 synthetic data generator and seeds.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import axiom_v10 as a

def benchmark():
    rows=[]
    for seed in range(100,112):
        for env in a.ENV:
            core,x,y=a.data(seed,env)
            for period in (4,8,16):
                weights=np.array([.85,.85,0.,0.,0.,0.,0.,0.])
                mask=np.arange(a.D)<2
                errors=[]; cost=[]
                for t in range(a.B):
                    audit=t%period==0
                    obs=x[t] if audit else x[t][:,mask]
                    active=obs[:,mask] if audit else obs
                    pred=.95*core[t]+active@weights[mask]
                    errors.append(np.mean(pred*y[t]<=0))
                    cost.append(1+(a.D if audit else mask.sum()))
                    if audit:
                        weights=(obs*y[t,:,None]).mean(axis=0)
                        mask=np.zeros(a.D,dtype=bool)
                        mask[np.argsort(abs(weights))[-2:]]=True
                rows.append((seed,env,period,1-np.mean(errors),np.mean(cost)))
    for period in (4,8,16):
        r=[v for v in rows if v[2]==period]
        print(period, len(r), np.mean([v[3] for v in r]), np.mean([v[4] for v in r]))
    return rows

if __name__=="__main__":
    benchmark()
