"""Exploratory paired-prediction disagreement certificate, synthetic only."""
import json
import numpy as np

N, REPS, DELTA = 12000, 200, .05
GRID = np.array([.02,.05,.1,.2,.4,.6,.8,.95,.99])
SCENARIOS = ('rare','abrupt','recurring','anti_context')

def experiment():
    t=np.arange(1,N+1)
    rows=[]
    for j,scenario in enumerate(SCENARIOS):
        acc={policy:[] for policy in ('fixed','context')}
        for seed in range(1000,1000+REPS):
            rng=np.random.default_rng(seed+10000*j)
            context=rng.random(N)<.25
            if scenario=='rare': q=np.where(context,.015,.001)
            elif scenario=='abrupt': q=np.where(t<=N//2,.002,.035)
            elif scenario=='recurring': q=np.where((t//1500)%2,.025,.002)
            else: q=np.where(context,.001,.025)
            d=rng.random(N)<q
            u=rng.random(N)
            truth=np.cumsum(d)/t
            for policy in acc:
                p=np.full(N,.15) if policy=='fixed' else np.where(context,.30,.10)
                floor=.15 if policy=='fixed' else .10
                a=u<p; hit=a&d
                z=np.cumsum(hit/p)/t
                old=np.minimum(1,z+np.sqrt(np.log(t*(t+1)/DELTA)/(2*t*floor**2)))
                upper=np.ones(N)
                for h in GRID*(-np.log1p(-floor)):
                    theta=-np.log1p(-(-np.expm1(-h))/p)
                    upper=np.minimum(upper,(np.cumsum(theta*hit)+np.log(len(GRID)/DELTA))/(h*t))
                acc[policy].append([a.mean(),truth[-1],old[-1],upper[-1],np.any(truth>old+1e-12),np.any(truth>upper+1e-12),np.mean(upper<=.02)])
        for policy,values in acc.items():
            m=np.mean(values,axis=0)
            rows.append(dict(scenario=scenario,policy=policy,reps=REPS,audit_rate=m[0],truth=m[1],hoeffding=m[2],certificate=m[3],hoeffding_failure=m[4],certificate_failure=m[5],fraction_certified_below_2pct=m[6]))
    return rows

if __name__=='__main__':
    rows=experiment()
    print(json.dumps(rows,indent=2))
