"""Exploratory relational acquisition. See PROTOCOL.md in repository."""
import json,time,platform
from pathlib import Path
import numpy as np
import sklearn
from sklearn.datasets import load_digits,load_wine,load_iris
from sklearn.model_selection import train_test_split
from sklearn.metrics import mutual_info_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from threadpoolctl import threadpool_limits
D=6; COST=.02; POW=3**np.arange(D); STATES=3**D
TASKS=('xor','routed_xor','digits','wine','iris')
DIGITS=(np.arange(STATES)[:,None]//POW)%3
DEPTH=(DIGITS!=0).sum(1)

def data(task,seed):
    rng=np.random.default_rng(seed)
    if task in ('xor','routed_xor'):
        x=rng.integers(0,2,(3000,D)); y=x[:,1]^x[:,2]
        if task=='routed_xor': y=np.where(x[:,0]==0,y,x[:,3]^x[:,4])
        y=y^(rng.random(len(y))<.05)
        return x[:2000],y[:2000],x[2000:],y[2000:]
    ds={'digits':load_digits,'wine':load_wine,'iris':load_iris}[task]()
    y=(ds.target%2==1 if task=='digits' else ds.target==(0 if task=='wine' else 1)).astype(int)
    tr,te=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=seed)
    x=(ds.data>np.median(ds.data[tr],axis=0)).astype(int)
    scores=np.array([mutual_info_score(y[tr],x[tr,j]) for j in range(x.shape[1])])
    ix=np.argsort(-scores,kind='stable')[:D]
    if len(ix)<D: # Iris has only 4 raw features; constant padding costs nothing unless acquired.
        x=np.pad(x[:,ix],((0,0),(0,D-len(ix))))
    else: x=x[:,ix]
    return x[tr],y[tr],x[te],y[te]

def fit(x,y):
    counts=np.zeros((STATES,2))
    for mask in range(1<<D):
        use=(mask>>np.arange(D))&1
        state=((x+1)*use)@POW
        counts+=np.bincount(2*state+y,minlength=2*STATES).reshape(STATES,2)
    counts+=.25*2.**(D-DEPTH[:,None])
    mass=counts.sum(1); risk=counts.min(1)/mass; label=counts.argmax(1)
    greedy=np.full(STATES,-1); two=greedy.copy(); exact=greedy.copy()
    v1=risk.copy(); v2=risk.copy(); v=risk.copy()
    for s in np.argsort(-DEPTH,kind='stable'):
        for j in np.flatnonzero(DIGITS[s]==0):
            a=s+POW[j]; b=s+2*POW[j]; p=mass[a]/mass[s]
            assert abs(p+mass[b]/mass[s]-1)<1e-12
            for vals,out,act in ((risk,v1,greedy),(v1,v2,two),(v,v,exact)):
                q=COST+p*vals[a]+(1-p)*vals[b]
                if q<out[s]-1e-12: out[s]=q; act[s]=j
    assert v[0]<=v2[0]+1e-12 and v2[0]<=v1[0]+1e-12
    return label,greedy,two,exact,(float(v1[0]),float(v2[0]),float(v[0]))

def predict(x,label,act,commit=None):
    pred=[]; cost=[]
    for row in x:
        s=0; n=0
        while act[s]>=0:
            j=act[s]; s+=int((row[j]+1)*POW[j]); n+=1
            if commit is not None and commit[s]>=0:
                j=commit[s]; s+=int((row[j]+1)*POW[j]); n+=1
        pred.append(label[s]); cost.append(n)
    return np.array(pred),np.array(cost)

def run(task,seed):
    x,y,z,t=data(task,seed)
    start=time.perf_counter(); label,g,two,exact,root=fit(x,y); fit_us=(time.perf_counter()-start)*1e6
    start=time.perf_counter(); tree=DecisionTreeClassifier(max_depth=D,min_samples_leaf=5,random_state=seed).fit(x,y); tree_us=(time.perf_counter()-start)*1e6
    start=time.perf_counter(); forest=RandomForestClassifier(n_estimators=100,max_depth=D,min_samples_leaf=3,random_state=seed,n_jobs=1).fit(x,y); forest_us=(time.perf_counter()-start)*1e6
    policies={
        'none':lambda:(np.full(len(z),label[0]),np.zeros(len(z))),
        'greedy':lambda:predict(z,label,g),
        'two_step':lambda:predict(z,label,two,g),
        'exact':lambda:predict(z,label,exact),
        'full_table':lambda:(label[(z+1)@POW],np.full(len(z),D)),
        'tree':lambda:(tree.predict(z),np.asarray(tree.decision_path(z).sum(1)).ravel()-1),
        'forest_full':lambda:(forest.predict(z),np.full(len(z),D))}
    rows=[]
    for method,fn in policies.items():
        p,c=fn(); times=[]
        for _ in range(3):
            start=time.perf_counter(); pp,cc=fn(); times.append(time.perf_counter()-start)
            assert np.array_equal(p,pp) and np.array_equal(c,cc)
        assert np.all((c>=0)&(c<=D))
        acc=float(np.mean(p==t)); cost=float(c.mean())
        rows.append(dict(task=task,seed=seed,method=method,n_test=len(t),accuracy=acc,cost=cost,objective=1-acc+COST*cost,us_per_case=float(np.median(times)*1e6/len(t)),shared_table_fit_us=fit_us,tree_fit_us=tree_us,forest_fit_us=forest_us,root_values=root))
    return rows

def main():
    with threadpool_limits(limits=1): rows=[r for task in TASKS for seed in range(8100,8110) for r in run(task,seed)]
    summary=[]; decisions=[]
    for task in TASKS:
        ds={}
        for m in ('none','greedy','two_step','exact','full_table','tree','forest_full'):
            rr=[r for r in rows if r['task']==task and r['method']==m]
            ds[m]=dict(task=task,method=m,**{k:float(np.mean([r[k] for r in rr])) for k in ('accuracy','cost','objective','us_per_case')}); summary.append(ds[m])
        diff=ds['two_step']['objective']-ds['greedy']['objective']
        decisions.append(dict(task=task,difference=diff,passes=bool(diff<0 if 'xor' in task else diff<=.01)))
    result=dict(versions=dict(python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__),summary=summary,decisions=decisions,rows=rows,validation='branch probabilities, root value ordering, deterministic prediction/cost and query bounds checked')
    Path(__file__).with_name('results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('versions','summary','decisions','validation')},indent=2))
if __name__=='__main__': main()
