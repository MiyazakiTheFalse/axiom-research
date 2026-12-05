"""External validation of frozen Axiom value gate. See PROTOCOL.md."""
import json, time, platform
from pathlib import Path
import numpy as np
import sklearn
from scipy.special import ndtr, expit
from sklearn.datasets import load_digits, load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

SEEDS=range(7100,7110)
THRESHOLDS=[.55,.65,.75,.85,.9,.95,.975,.99]

def dataset(name):
    d=load_digits() if name=='digits' else load_wine()
    y=(d.target%2==1) if name=='digits' else (d.target==0)
    return d.data.astype(float), y.astype(int)

def prepare(x,y,tr):
    keep=x[tr].std(0)>1e-12
    x=x[:,keep]; a=x[tr][y[tr]==0]; b=x[tr][y[tr]==1]
    midpoint=(a.mean(0)+b.mean(0))/2
    scale=np.maximum(np.sqrt((a.var(0)+b.var(0))/2),np.maximum(.05*x[tr].std(0),1e-6))
    x=(x-midpoint)/scale
    w=(x[tr][y[tr]==1].mean(0)-x[tr][y[tr]==0].mean(0))/2
    order=np.argsort(-abs(w),kind='stable')
    return x[:,order],w[order],.5*np.log(y[tr].mean()/(1-y[tr].mean()))

def fit_models(x,y,tr):
    return [LogisticRegression(C=1,max_iter=1000).fit(x[tr,:k],y[tr]) for k in range(1,x.shape[1]+1)]

def predict_logistic(x,models,kind,k=1,threshold=.9):
    # Same single-case interface for timing all policies; model training excluded.
    pred=[]; cost=[]; d=x.shape[1]
    coefs=[m.coef_[0] for m in models]; biases=[m.intercept_[0] for m in models]
    limit=np.log(threshold/(1-threshold))
    for row in x:
        if kind=='cascade':
            for j in range(d):
                z=float(np.dot(row[:j+1],coefs[j])+biases[j])
                if abs(z)>=limit or j==d-1: break
        else:
            j=k-1; z=float(np.dot(row[:k],coefs[j])+biases[j])
        pred.append(int(z>=0)); cost.append(j+1)
    return np.asarray(pred),np.asarray(cost)

def gate(x,y,w0,prior,seed,audit=True):
    rng=np.random.default_rng(seed+19001); w=w0.copy(); d=len(w); pred=[]; cost=[]
    for start in range(0,len(y),96):
        stop=min(start+96,len(y)); audited=[]
        wp=np.sign(w)*np.maximum(abs(w)-.10,0); wp[0]=w0[0]
        order=np.argsort(-abs(wp[1:]),kind='stable')+1
        for i in range(start,stop):
            a=audit and rng.random()<.125
            s=prior+wp[0]*x[i,0]; n=1
            for j in order:
                v=abs(wp[j]); ss=abs(s)
                if v<1e-9: break
                err=expit(-2*ss)
                gain=err-((1-err)*ndtr((-ss-v*v)/v)+err*ndtr((ss-v*v)/v))
                if gain<=.01: break
                s+=wp[j]*x[i,j]; n+=1
            pred.append(int(s>=0)); cost.append(d if a else n)
            if a: audited.append(i)
        # Only after all current batch predictions; class-balanced audited estimates.
        if audited:
            idx=np.array(audited); a=idx[y[idx]==0]; b=idx[y[idx]==1]
            if len(a) and len(b):
                est=(x[b].mean(0)-x[a].mean(0))/2
                w[1:]=.5*w[1:]+.5*est[1:]
    return np.asarray(pred),np.asarray(cost)

def metrics(y,p,c):
    return dict(accuracy=float(np.mean(y==p)),balanced_accuracy=float(balanced_accuracy_score(y,p)),cost=float(np.mean(c)))

def choose(candidates,dense):
    eligible=[r for r in candidates if r['accuracy']>=dense-.01]
    return min(eligible,key=lambda r:(r['cost'],-r['accuracy'])) if eligible else min(candidates,key=lambda r:(-r['accuracy'],r['cost']))

def run(name,seed):
    x,y=dataset(name); allidx=np.arange(len(y))
    tr,rest=train_test_split(allidx,test_size=.4,random_state=seed,stratify=y)
    va,te=train_test_split(rest,test_size=.5,random_state=seed+10000,stratify=y[rest])
    assert not(set(tr)&set(va) or set(tr)&set(te) or set(va)&set(te))
    x,w,prior=prepare(x,y,tr); d=x.shape[1]; models=fit_models(x,y,tr)
    fixed=[dict(k=k,**metrics(y[va],*predict_logistic(x[va],models,'fixed',k))) for k in range(1,d+1)]
    casc=[dict(threshold=t,**metrics(y[va],*predict_logistic(x[va],models,'cascade',threshold=t))) for t in THRESHOLDS]
    bestf=choose(fixed,fixed[-1]['accuracy']); bestc=choose(casc,fixed[-1]['accuracy'])
    policies={'dense':lambda:predict_logistic(x[te],models,'fixed',d), 'core':lambda:predict_logistic(x[te],models,'fixed',1), 'fixed_prefix':lambda:predict_logistic(x[te],models,'fixed',bestf['k']), 'cascade':lambda:predict_logistic(x[te],models,'cascade',threshold=bestc['threshold']), 'axiom':lambda:gate(x[te],y[te],w,prior,seed), 'axiom_frozen':lambda:gate(x[te],y[te],w,prior,seed,False)}
    rows=[]
    for method in np.random.default_rng(seed+123).permutation(list(policies)):
        fn=policies[method]; times=[]; p,c=fn()
        for _ in range(3):
            t=time.perf_counter(); p2,c2=fn(); times.append(time.perf_counter()-t)
            assert np.array_equal(p,p2) and np.array_equal(c,c2)
        assert np.all((c>=1)&(c<=d))
        rows.append(dict(dataset=name,seed=seed,method=method,n_train=len(tr),n_val=len(va),n_test=len(te),features=d,chosen_k=bestf['k'],chosen_threshold=bestc['threshold'],**metrics(y[te],p,c),us_per_case=float(np.median(times)*1e6/len(te))))
    return rows

def main():
    with threadpool_limits(limits=1):
        rows=[r for name in ('digits','wine') for seed in SEEDS for r in run(name,seed)]
    summary=[]; decisions=[]
    for name in ('digits','wine'):
        ds={}
        for m in ('dense','core','fixed_prefix','cascade','axiom','axiom_frozen'):
            rr=[r for r in rows if r['dataset']==name and r['method']==m]
            ds[m]=dict(dataset=name,method=m,**{k:float(np.mean([r[k] for r in rr])) for k in ('accuracy','balanced_accuracy','cost','us_per_case')})
            summary.append(ds[m])
        a=ds['axiom']; c=ds['cascade']; d=ds['dense']; s=1-a['cost']/c['cost']; da=a['accuracy']-d['accuracy']; ca=a['accuracy']-c['accuracy']
        decisions.append(dict(dataset=name,cost_saving=s,accuracy_vs_dense=da,accuracy_vs_cascade=ca,passes=bool(s>=.15 and da>=-.01 and ca>=-.01)))
    result=dict(versions=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__),summary=summary,decisions=decisions,rows=rows,validation='disjoint partitions, deterministic predictions and feature counts checked; three timed repeats per policy')
    Path(__file__).with_name('results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('versions','summary','decisions','validation')},indent=2))

if __name__=='__main__': main()
