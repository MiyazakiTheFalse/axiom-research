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

function mean(a){return a.reduce((s,x)=>s+x,0)/a.length}

function paired(rows,a,b){
 const diffs=Array.from({length:20},(_,i)=>mean(envs.map(env=>rows.find(x=>x.seed===2000+i&&x.env===env&&x.method===a).accuracy-rows.find(x=>x.seed===2000+i&&x.env===env&&x.method===b).accuracy)));
 const r=rng(789),boot=[];for(let i=0;i<5000;i++){let s=0;for(let j=0;j<20;j++)s+=diffs[Math.floor(r()*20)];boot.push(s/20)}boot.sort((x,y)=>x-y);
 return {candidate:a,baseline:b,mean_difference:mean(diffs),ci95:[boot[125],boot[4874]]};
}

function experiment(){
 const rows=[];
 for(let seed=2000;seed<2020;seed++)for(const env of envs){
  const data=makeData(seed,env);
  for(const method of methods)rows.push({seed,env,method,...run(data,method,seed)});
 }
 const summary=methods.map(method=>{const rr=rows.filter(x=>x.method===method);return{method,accuracy:mean(rr.map(x=>x.accuracy)),cost:mean(rr.map(x=>x.cost)),by_env:Object.fromEntries(envs.map(env=>[env,mean(rr.filter(x=>x.env===env).map(x=>x.accuracy))]))}});
 const comparisons=["periodic8_refresh","periodic8_all","spread_random","periodic8"].map(b=>paired(rows,"spread_oldest",b));comparisons.push(paired(rows,"spread_reactive","spread_oldest"));
 const check=makeData(2000,"rapid");if(JSON.stringify(run(check,"spread_reactive",2000))!==JSON.stringify(run(check,"spread_reactive",2000)))throw Error("replay");
 return {summary,comparisons,rows,validation:"All matched costs exact; deterministic replay passed."};
}
console.log(JSON.stringify(experiment(),null,2));
