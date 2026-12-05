// Axiom v1.2 — finite-population synthetic classification audit benchmark.
// Run: node irreducibility.js
// No dependencies. Floating-point calculations, exhaustive small-case checks.
function popcount(x){let n=0;while(x){x&=x-1;n++}return n}

function logFactorials(N){const f=[0];for(let i=1;i<=N;i++)f.push(f[i-1]+Math.log(i));return f}

function miss(N,m,k,q,f=logFactorials(N)){
  if(!Number.isInteger(N)||!Number.isInteger(m)||!Number.isInteger(k)||N<1||m<0||m>N||k<0||k>N||q<0||q>1)throw Error("invalid parameters");
  if(m===0||k===0||q===0)return 1;
  if(k===N)return Math.pow(1-q,m);
  if(m===1)return 1-q*k/N;
  const lc=(n,r)=>r<0||r>n?-Infinity:f[n]-f[r]-f[n-r];
  const den=lc(N,k);
  let sum=0;
  for(let h=Math.max(0,k-(N-m));h<=Math.min(m,k);h++){
    if(q===1&&h>0)continue;
    sum+=Math.exp(lc(m,h)+lc(N-m,k-h)-den+(h===0?0:h*Math.log1p(-q)));
  }
  return Math.min(1,Math.max(0,sum));
}

function budget(N,m,q,delta){
  const f=logFactorials(N);
  if(miss(N,m,N,q,f)>delta+1e-12)return null;
  let lo=0,hi=N;
  while(lo<hi){const k=Math.floor((lo+hi)/2);if(miss(N,m,k,q,f)<=delta+1e-12)hi=k;else lo=k+1}
  return {k:lo,miss:miss(N,m,lo,q,f),previous:lo?miss(N,m,lo-1,q,f):null};
}

function check(){
 let cases=0, comparisons=0,max_error=0;
 for(let N=1;N<=9;N++){
   const size=1<<N,counts=Array.from({length:size},(_,i)=>popcount(i)),f=logFactorials(N);
   const sizeCounts=Array(N+1).fill(0);for(const c of counts)sizeCounts[c]++;
   for(const q of [1,.8]){
     const truth=Array.from({length:N+1},(_,m)=>Array.from({length:N+1},(_,k)=>miss(N,m,k,q,f)));
     cases+=(N+1)*(N+1);
     for(let d=0;d<size;d++){
       const sums=Array(N+1).fill(0);
       for(let s=0;s<size;s++)sums[counts[s]]+=Math.pow(1-q,counts[d&s]);
       for(let k=0;k<=N;k++){
          const err=Math.abs(sums[k]/sizeCounts[k]-truth[counts[d]][k]);max_error=Math.max(max_error,err);comparisons++;
          if(err>1e-10)throw Error("exhaustive mismatch");
       }
     }
   }
 }
 return {parameter_cases:cases,exhaustive_comparisons:comparisons,max_absolute_error:max_error};
}

function experiment(){
 const N=12000,delta=.05,rows=[];
 for(const m of [1200,120,60,12,1])for(const q of [1,.8]){
  const b=budget(N,m,q,delta);
  if(b&&(!(b.miss<=delta+1e-12)||(b.k>0&&!(b.previous>delta+1e-12))))throw Error("budget boundary failure");
  rows.push({N,m,disagreement_fraction:m/N,sensitivity:q,delta,minimum_audits:b?.k??null,omitted_fraction:b?1-b.k/N:null,miss_at_minimum:b?.miss??null,miss_one_fewer:b?.previous??null,miss_full_audit:miss(N,m,N,q)});
 }
 return {validation:check(),rows};
}

console.log(JSON.stringify(experiment(),null,2));
