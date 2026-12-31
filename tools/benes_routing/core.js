'use strict';
// Research-only, dependency-free exact Benes permutation routing.
const DEFAULT_LIMITS = Object.freeze({maxWires: 131072, maxSwitches: 4000000});
function integer(x, name) {
  if (!Number.isSafeInteger(x) || x < 0) throw new RangeError(name);
  return x;
}
function budget(limits = DEFAULT_LIMITS) {
  if (!limits || typeof limits !== 'object') throw new TypeError('limits');
  return {maxWires: integer(limits.maxWires, 'maxWires'), maxSwitches: integer(limits.maxSwitches, 'maxSwitches')};
}
function dimensions(n, limits) {
  integer(n, 'wire count');
  if (n < 1 || n > limits.maxWires) throw new RangeError('wire count');
  let power = 1, k = 0;
  while (power < n) { power *= 2; k++; }
  if (power !== n) throw new RangeError('wire count must be a power of two');
  const depth = k ? 2*k-1 : 0;
  if (!Number.isSafeInteger(depth*n/2) || depth*n/2 > limits.maxSwitches) throw new RangeError('switch budget');
  return {k, depth};
}
function validatePermutation(p, n) {
  if (!Array.isArray(p) || p.length !== n) throw new TypeError('permutation length');
  const seen = new Uint8Array(n);
  for (const x of p) {
    if (!Number.isSafeInteger(x) || x < 0 || x >= n || seen[x]) throw new RangeError('not a permutation');
    seen[x] = 1;
  }
}
function schedule(k) {
  const bits = [];
  for (let b=0;b<k;b++) bits.push(b);
  for (let b=k-2;b>=0;b--) bits.push(b);
  return bits;
}
function lowerWire(j, b) {
  const s = 2**b;
  return Math.floor(j/s)*2*s + j%s;
}
function switchIndex(w,b) {
  const s=2**b;
  return Math.floor(w/(2*s))*s + w%s;
}
// Certificate: input-to-output permutation convention. Each stage consists of
// N/2 binary switch bits indexed by ascending lower-numbered physical wire.
function routePowerOfTwo(permutation, limits=DEFAULT_LIMITS) {
  if (!Array.isArray(permutation)) throw new TypeError('permutation');
  limits=budget(limits);
  const N=permutation.length,{k,depth}=dimensions(N,limits);
  validatePermutation(permutation,N);
  const bits=schedule(k), stages=bits.map(()=>Array(N/2).fill(0));
  function put(stage, pairLower, value) {
    stages[stage][switchIndex(pairLower,bits[stage])]=value;
  }
  function rec(p, offset, stride, first, last) {
    const n=p.length;
    if(n===1)return;
    if(n===2){put(first,offset,p[0]);return;}
    // Two involutions on edges of the degree-two bipartite input/output pair
    // graph. They connect the two edges meeting an input or output switch.
    const inverse=Array(n);
    p.forEach((v,i)=>{inverse[v]=i;});
    const color=new Int8Array(n).fill(-1);
    for(let i=0;i<n;i++)if(color[i]<0){
      color[i]=0;const queue=[i];for(let q=0;q<queue.length;q++){
        let e=queue[q],ip=e%2===0?e+1:e-1, out=p[e],op=inverse[out%2===0?out+1:out-1];
        for(let peer of [ip,op]){
          if(color[peer]<0){color[peer]=1-color[e];queue.push(peer);}
          else if(color[peer]===color[e])throw Error('alternation invariant');
        }
      }
    }
    const sub=[Array(n/2),Array(n/2)];
    for(let j=0;j<n/2;j++){
      put(first,offset+stride*2*j,color[2*j]); // color=input parity XOR first switch
      put(last,offset+stride*2*j,color[inverse[2*j]]); // parity=color XOR last switch
    }
    for(let i=0;i<n;i++)sub[color[i]][Math.floor(i/2)]=Math.floor(p[i]/2);
    rec(sub[0],offset,stride*2,first+1,last-1);
    rec(sub[1],offset+stride,stride*2,first+1,last-1);
  }
  rec(permutation,0,1,0,depth-1);
  return {kind:'benes-route',version:1,wires:N,stages};
}
// Separate verifier: derive topology from N; do not call/assume router.
function replay(certificate, limits=DEFAULT_LIMITS) {
  limits=budget(limits);
  if (!certificate || certificate.kind!=='benes-route' || certificate.version!==1)throw new TypeError('route format');
  const N=certificate.wires,{k,depth}=dimensions(N,limits),bits=schedule(k);
  if(!Array.isArray(certificate.stages)||certificate.stages.length!==depth)throw new TypeError('stage count');
  const wires=Array.from({length:N},(_,i)=>i);
  for(let stage=0;stage<depth;stage++){
    const row=certificate.stages[stage],b=bits[stage],s=2**b;
    if(!Array.isArray(row)||row.length!==N/2)throw new TypeError('switch count');
    for(let j=0;j<N/2;j++){
      const v=row[j];if(v!==0&&v!==1)throw new TypeError('switch bit');
      if(v===1){const lo=lowerWire(j,b),hi=lo+s;[wires[lo],wires[hi]]=[wires[hi],wires[lo]];}
    }
  }
  const output=Array(N);wires.forEach((input,destination)=>{output[input]=destination;});
  return output;
}
function verifyRoute(permutation, certificate, limits=DEFAULT_LIMITS) {
  limits=budget(limits);
  if(!Array.isArray(permutation))throw new TypeError('permutation');
  dimensions(permutation.length,limits);validatePermutation(permutation,permutation.length);
  const actual=replay(certificate,limits);
  return actual.length===permutation.length&&actual.every((v,i)=>v===permutation[i]);
}
module.exports={DEFAULT_LIMITS,routePowerOfTwo,replay,verifyRoute};
