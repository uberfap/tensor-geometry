'use strict';
const core=require('./core.js');
function logicalSize(n,limits){
  if(!Number.isSafeInteger(n)||n<0)throw new RangeError('logical wire count');
  if(!limits||!Number.isSafeInteger(limits.maxWires)||n>limits.maxWires)throw new RangeError('wire budget');
  let N=1;while(N<n){N*=2;if(!Number.isSafeInteger(N))throw new RangeError('padded size');}
  if(N>limits.maxWires)throw new RangeError('padded wire budget');
  const depth=N===1?0:2*Math.log2(N)-1;
  if(!Number.isSafeInteger(limits.maxSwitches)||limits.maxSwitches<0||!Number.isSafeInteger(depth*N/2)||depth*N/2>limits.maxSwitches)throw new RangeError('switch budget');
  return N;
}
function checkedPairs(n,pairs){
  if(!Array.isArray(pairs)||pairs.length>n)throw new TypeError('partial assignments');
  const usedIn=new Uint8Array(n),usedOut=new Uint8Array(n);
  for(let pair of pairs){
    if(!Array.isArray(pair)||pair.length!==2)throw new TypeError('assignment pair');
    const [i,o]=pair;
    if(!Number.isSafeInteger(i)||!Number.isSafeInteger(o)||i<0||o<0||i>=n||o>=n||usedIn[i]||usedOut[o])throw new RangeError('not a partial bijection');
    usedIn[i]=1;usedOut[o]=1;
  }
  return {usedIn,usedOut};
}
function completePartial(n,pairs,limits=core.DEFAULT_LIMITS){
  const N=logicalSize(n,limits),{usedIn,usedOut}=checkedPairs(n,pairs),p=Array.from({length:N},(_,i)=>i);
  for(let [i,o] of pairs)p[i]=o;
  let o=0;
  for(let i=0;i<n;i++)if(!usedIn[i]){
    while(o<n&&usedOut[o])o++;
    if(o===n)throw Error('bijection invariant');
    p[i]=o++;
  }
  // Padded dummy wires are fixed individually, not merely as a set.
  return p;
}
function routePartial(n,pairs,limits=core.DEFAULT_LIMITS){
  const p=completePartial(n,pairs,limits);
  return {kind:'benes-logical-route',version:1,logicalWires:n,route:core.routePowerOfTwo(p,limits)};
}
function routePermutation(permutation,limits=core.DEFAULT_LIMITS){
  if(!Array.isArray(permutation))throw new TypeError('permutation');
  logicalSize(permutation.length,limits);
  return routePartial(permutation.length,permutation.map((o,i)=>[i,o]),limits);
}
// No trusted-request acceptance derives from a certificate alone; the caller
// supplies the required size and assignments to verifyPartial/verifyPermutation.
function replayLogical(certificate,limits=core.DEFAULT_LIMITS){
  if(!certificate||certificate.kind!=='benes-logical-route'||certificate.version!==1)throw new TypeError('logical route format');
  const n=certificate.logicalWires,N=logicalSize(n,limits);
  if(!certificate.route||certificate.route.wires!==N)throw new TypeError('noncanonical padding');
  const p=core.replay(certificate.route,limits);
  for(let i=n;i<N;i++)if(p[i]!==i)throw new RangeError('dummy not fixed');
  for(let i=0;i<n;i++)if(p[i]>=n)throw new RangeError('real wire routed to dummy');
  return p.slice(0,n);
}
function verifyPartial(n,pairs,certificate,limits=core.DEFAULT_LIMITS){
  logicalSize(n,limits);checkedPairs(n,pairs);
  const p=replayLogical(certificate,limits);
  return p.length===n&&pairs.every(([i,o])=>p[i]===o);
}
function verifyPermutation(permutation,certificate,limits=core.DEFAULT_LIMITS){
  if(!Array.isArray(permutation))throw new TypeError('permutation');
  logicalSize(permutation.length,limits);
  return verifyPartial(permutation.length,permutation.map((o,i)=>[i,o]),certificate,limits);
}
// The physical Benes bit schedule is palindromic, each stage is an
// involution, and dummy wires are fixed. Reversing stages is the inverse.
function invertLogical(certificate,limits=core.DEFAULT_LIMITS){
  replayLogical(certificate,limits);
  return {kind:'benes-logical-route',version:1,logicalWires:certificate.logicalWires,
    route:{kind:'benes-route',version:1,wires:certificate.route.wires,stages:certificate.route.stages.slice().reverse().map(row=>row.slice())}};
}
module.exports={completePartial,routePartial,routePermutation,replayLogical,verifyPartial,verifyPermutation,invertLogical};
