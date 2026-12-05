"use strict";
// Synthetic streaming classification. Node.js; no dependencies.
function rng(seed){let s=seed>>>0;return()=>{s=(s+0x6D2B79F5)|0;let t=Math.imul(s^s>>>15,1|s);t^=t+Math.imul(t^t>>>7,61|t);return((t^t>>>14)>>>0)/4294967296}}
const B=120,N=96,D=8;
const envs=["stable","recurring","rapid","gradual","sign_change","correlated","no_signal"];
const methods=["periodic8","periodic8_refresh","periodic8_all","spread_random","spread_oldest","spread_reactive","core_only","dense_refresh"];
function makeData(seed,env){
 const r=rng(seed),norm=()=>Math.sqrt(-2*Math.log(Math.max(r(),1e-15)))*Math.cos(2*Math.PI*r());
 const batches=[];
 for(let t=0;t<B;t++){
  const mu=Array(D).fill(0);mu[0]=mu[1]=.85;
  if(env==="recurring"&&Math.floor(t/30)%2){mu[0]=mu[1]=0;mu[2]=mu[3]=.85}
  if(env==="rapid"){mu.fill(0);let j=2*(Math.floor(t/10)%4);mu[j]=mu[j+1]=.85}
  if(env==="gradual"){let f=t/(B-1);mu[0]=mu[1]=.85*(1-f);mu[4]=mu[5]=.85*f}
  if(env==="sign_change"&&t>=60){mu[0]=mu[1]=-.55;mu[6]=mu[7]=1.2}
  if(env==="correlated"){mu.fill(0);let j=Math.floor(t/30)%2?4:0;mu[j]=mu[j+1]=.85;mu[j+2]=.65}
  if(env==="no_signal")mu.fill(0);
  const y=new Int8Array(N),core=new Float64Array(N),x=new Float64Array(N*D);
  for(let i=0;i<N;i++){
   y[i]=r()<.5?-1:1;core[i]=.95*y[i]+norm();let common=[norm(),norm()];
   for(let j=0;j<D;j++)x[i*D+j]=mu[j]*y[i]+(env==="correlated"?.9*common[Math.floor(j/4)]+Math.sqrt(.19)*norm():norm());
  }batches.push({y,core,x});
 }return batches;
}

function run(data,method,seed){
 let w=Array(D).fill(0);w[0]=w[1]=.85;
 let last=Array(D).fill(-1),spent=0,total=0,correct=0,weak=false,probes=0,second=0;
 const r=rng(seed+90000); 
 for(let t=0;t<B;t++){
  const {y,core,x}=data[t],order=Array.from({length:D},(_,i)=>i).sort((a,b)=>Math.abs(w[b])-Math.abs(w[a])||a-b);
  const coreOnly=method==="core_only",dense=method==="dense_refresh",periodic=method.startsWith("periodic"),spread=method.startsWith("spread");
  const active=coreOnly?[]:dense?order:order.slice(0,2);
  let extra=[],pos=t%8;
  if(pos===0)spent=0;
  let omitted=order.filter(j=>!active.includes(j));
  if(periodic&&pos===0)extra=omitted;
  if(spread){
   let n=Math.floor((pos+1)*6/8)-Math.floor(pos*6/8);
   if(method==="spread_reactive"){let remain=6-spent;n=Math.max(0,remain-3*(7-pos),Math.min(remain,weak?3:n));}
   if(method==="spread_random"){for(let j=omitted.length-1;j>0;j--){const k=Math.floor(r()*(j+1));[omitted[j],omitted[k]]=[omitted[k],omitted[j]]}}
   else omitted.sort((a,b)=>last[a]-last[b]||a-b);
   extra=omitted.slice(0,n);spent+=extra.length;
   if(pos===7&&spent!==6)throw Error("window budget");
  }
  const acquired=active.concat(extra),pred=(method==="periodic8_all"||spread)?acquired:active;
  total+=(1+acquired.length)*N;probes+=extra.length;
  for(let i=0;i<N;i++){let s=.95*core[i];for(const j of pred)s+=w[j]*x[i*D+j];const hit=s*y[i]>0;correct+=hit;if(t>=60)second+=hit}
  const est=Array(D).fill(0);
  for(const j of acquired){for(let i=0;i<N;i++)est[j]+=x[i*D+j]*y[i]/N;last[j]=t}
  let expected=0,actual=0;
  for(const j of active){expected+=Math.abs(w[j]);actual+=Math.sign(w[j])*est[j]}
  weak=expected>0&&actual<.75*expected;
  if(method==="periodic8"){if(pos===0)w=est}
  else for(const j of acquired)w[j]=.5*w[j]+.5*est[j];
 }
 let cost=total/(B*N);if(method!=="core_only"&&method!=="dense_refresh"&&cost!==3.75)throw Error("cost");
 return {accuracy:correct/(B*N),cost,second_half_accuracy:second/(B*N/2),probes};
}


function cdf(z){const a=Math.abs(z),t=1/(1+.2316419*a),v=1-.3989422804014327*Math.exp(-a*a/2)*t*(.31938153+t*(-.356563782+t*(1.781477937+t*(-1.821255978+t*1.330274429))));return z>=0?v:1-v}

function gain(s,w){s=Math.abs(s);w=Math.abs(w);if(w<1e-9)return 0;const err=1/(1+Math.exp(2*s));return Math.max(0,err-((1-err)*cdf((-s-w*w)/w)+err*cdf((s-w*w)/w)))}

function sequential(data,family,threshold,seed){
 let w=Array(D).fill(0);w[0]=w[1]=.85;
 const r=rng(seed+73119);let total=0,correct=0,audits=0,used=0;
 for(const {y,core,x} of data){
   const order=Array.from({length:D},(_,j)=>j).sort((a,b)=>Math.abs(w[b])-Math.abs(w[a])||a-b);
   let count=0,est=Array(D).fill(0);
   for(let i=0;i<N;i++){
     const audit=r()<.125;let s=.95*core[i],n=0;
     for(const j of order){
       if(family==="top2"&&n>=2)break;
       if(family==="margin"&&Math.abs(s)>=threshold)break;
       if(family==="value"&&gain(s,w[j])<=threshold)break;
       s+=w[j]*x[i*D+j];n++;
     }
     correct+=s*y[i]>0;used+=n;total+=1+(audit?D:n);
     if(audit){audits++;count++;for(let j=0;j<D;j++)est[j]+=y[i]*x[i*D+j]}
   }
   if(count)for(let j=0;j<D;j++)w[j]=.5*w[j]+.5*est[j]/count;
 }
 return {accuracy:correct/(B*N),cost:total/(B*N),audit_rate:audits/(B*N),used_optional:used/(B*N)};
}

function avg(a){return a.reduce((s,x)=>s+x,0)/a.length}

function summary(rows,id){const r=rows.filter(x=>x.id===id);return {id,accuracy:avg(r.map(x=>x.accuracy)),cost:avg(r.map(x=>x.cost)),by_env:Object.fromEntries(envs.map(e=>[e,{accuracy:avg(r.filter(x=>x.env===e).map(x=>x.accuracy)),cost:avg(r.filter(x=>x.env===e).map(x=>x.cost))}]))}}

function ci(rows,a,b,key){
 const ds=Array.from({length:20},(_,i)=>avg(envs.map(env=>rows.find(x=>x.seed===6000+i&&x.env===env&&x.id===a)[key]-rows.find(x=>x.seed===6000+i&&x.env===env&&x.id===b)[key])));
 const r=rng(92814),boot=[];for(let i=0;i<5000;i++){let s=0;for(let j=0;j<20;j++)s+=ds[Math.floor(r()*20)];boot.push(s/20)}boot.sort((a,b)=>a-b);return{mean:avg(ds),ci95:[boot[125],boot[4874]]}
}


function shrunk(data,threshold,lambda,seed){
 let w=Array(D).fill(0);w[0]=w[1]=.85;
 const r=rng(seed+73119);let total=0,correct=0,audits=0,used=0;
 for(const {y,core,x} of data){
   const wp=w.map(v=>Math.sign(v)*Math.max(0,Math.abs(v)-lambda));
   const order=Array.from({length:D},(_,j)=>j).sort((a,b)=>Math.abs(wp[b])-Math.abs(wp[a])||a-b);
   let count=0,est=Array(D).fill(0);
   for(let i=0;i<N;i++){
     const audit=r()<.125;let s=.95*core[i],n=0;
     for(const j of order){
       if(gain(s,wp[j])<=threshold)break;
       s+=wp[j]*x[i*D+j];n++;
     }
     correct+=s*y[i]>0;used+=n;total+=1+(audit?D:n);
     if(audit){audits++;count++;for(let j=0;j<D;j++)est[j]+=y[i]*x[i*D+j]}
   }
   if(count)for(let j=0;j<D;j++)w[j]=.5*w[j]+.5*est[j]/count;
 }
 return {accuracy:correct/(B*N),cost:total/(B*N),audit_rate:audits/(B*N),used_optional:used/(B*N)};
}
function experiment3(){
 const fixed=[{id:"reactive",base:"spread_reactive"},{id:"periodic",base:"periodic8_refresh"},{id:"original_value",original:true}];
 const grid=[.05,.10,.15,.20].flatMap(lambda=>[.005,.01,.015].map(threshold=>({id:`shrink_${lambda}_${threshold}`,lambda,threshold})));
 function collect(start,end,policies){const rows=[];for(let seed=start;seed<end;seed++)for(const env of envs){const data=makeData(seed,env);for(const p of policies){const result=p.base?run(data,p.base,seed):p.original?sequential(data,"value",.01,seed):shrunk(data,p.threshold,p.lambda,seed);rows.push({seed,env,id:p.id,...result})}}return rows}
 const dev=collect(5000,5008,[...fixed,...grid]),base=summary(dev,"reactive");
 const list=grid.map(p=>({...p,...summary(dev,p.id)}));const eligible=list.filter(p=>p.accuracy>=base.accuracy-.0025&&envs.every(e=>p.by_env[e].accuracy>=base.by_env[e].accuracy-.01));
 const chosen=(eligible.length?eligible.sort((a,b)=>a.cost-b.cost||b.accuracy-a.accuracy):list.sort((a,b)=>b.accuracy-a.accuracy||a.cost-b.cost))[0];
 const choice={id:chosen.id,lambda:chosen.lambda,threshold:chosen.threshold,development_eligible:!!eligible.length};
 const policies=[...fixed,choice],rows=collect(6000,6020,policies),summaries=policies.map(p=>summary(rows,p.id)),baseline=summaries[0],s=summaries[3];
 const a=ci(rows,choice.id,"reactive","accuracy"),c=ci(rows,choice.id,"reactive","cost"),worst=Math.min(...envs.map(e=>s.by_env[e].accuracy-baseline.by_env[e].accuracy)),saving=1-s.cost/baseline.cost;
 const comparison={accuracy_difference:a,cost_difference:c,worst_environment_difference:worst,cost_saving:saving,passes_target:choice.development_eligible&&saving>=.15&&a.ci95[0]>=-.0025&&worst>=-.01};
 const againstOriginal={accuracy:ci(rows,choice.id,"original_value","accuracy"),cost:ci(rows,choice.id,"original_value","cost")};
 const d=makeData(6000,"rapid");if(JSON.stringify(shrunk(d,choice.threshold,choice.lambda,6000))!==JSON.stringify(shrunk(d,choice.threshold,choice.lambda,6000)))throw Error("replay");
 return {choice,development_summary:[...fixed,...grid].map(p=>summary(dev,p.id)),summaries,comparison,againstOriginal,development_rows:dev,rows,validation:"Deterministic replay passed; original baseline budget asserted."}
}
console.log(JSON.stringify(experiment3(),null,2));
