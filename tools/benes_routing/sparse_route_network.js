'use strict';
const core=require('./core.js');
const logical=require('./logical.js');
const DEFAULT_NETWORK_LIMITS=Object.freeze({...core.DEFAULT_LIMITS,maxValues:4096,maxLabels:5000000,maxFactors:5000000,maxEntries:10000000});
function nonnegative(x,name){if(!Number.isSafeInteger(x)||x<0)throw new RangeError(name);return x;}
function checkLimits(limits){
  if(!limits)throw new TypeError('network limits');
  for(let n of ['maxWires','maxSwitches','maxValues','maxLabels','maxFactors','maxEntries'])nonnegative(limits[n],n);
}
function mul(a,b,name){const t=a*b;if(!Number.isSafeInteger(t))throw new RangeError(name);return t;}
function add(a,b,name){const t=a+b;if(!Number.isSafeInteger(t))throw new RangeError(name);return t;}
function compileRouteNetwork(certificate, valueCount, limits=DEFAULT_NETWORK_LIMITS){
  checkLimits(limits);nonnegative(valueCount,'value count');
  if(valueCount<1||valueCount>limits.maxValues)throw new RangeError('value count');
  logical.replayLogical(certificate,limits);
  const n=certificate.logicalWires,N=certificate.route.wires,depth=certificate.route.stages.length,L=Math.max(depth,1);
  const labelCount=mul(L+1,N,'label count'),dummy=N-n,factorCount=add(mul(L,N,'factor count'),2*dummy,'factor count');
  const entries=add(mul(mul(L,N,'entries'),valueCount,'entries'),2*dummy,'entries');
  if(labelCount>limits.maxLabels||factorCount>limits.maxFactors||entries>limits.maxEntries)throw new RangeError('network budget');
  const factors=[];
  const eq=(a,b)=>factors.push({labels:[a,b],shape:[valueCount,valueCount],entries:Array.from({length:valueCount},(_,i)=>({indices:[i,i],value:1}))});
  const pin=a=>factors.push({labels:[a],shape:[valueCount],entries:[{indices:[0],value:1}]});
  const k=Math.log2(N),bits=[];
  for(let b=0;b<k;b++)bits.push(b);for(let b=k-2;b>=0;b--)bits.push(b);
  for(let stage=0;stage<L;stage++){
    // Explicit sparse equality factor for each wire, connecting successive
    // physical layers through the chosen switch. There is no d^4 switch tensor.
    if(depth===0){for(let w=0;w<N;w++)eq(stage*N+w,(stage+1)*N+w);continue;}
    const b=bits[stage],s=2**b,row=certificate.route.stages[stage];
    for(let w=0;w<N;w++){
      const index=Math.floor(w/(2*s))*s+w%s;
      const out=row[index]===0?w:(Math.floor(w/s)%2===0?w+s:w-s);
      eq(stage*N+w,(stage+1)*N+out);
    }
  }
  for(let w=n;w<N;w++){pin(w);pin(L*N+w);}
  return {kind:'sparse-equality-route-network',version:1,valueCount,
    inputs:Array.from({length:n},(_,i)=>i),outputs:Array.from({length:n},(_,i)=>L*N+i),factors};
}
// Independent semantic verifier: use graph components, not switch stages or
// routing synthesis. Trusted permutation and value count supplied separately.
function verifyRouteNetwork(permutation,valueCount,network,limits=DEFAULT_NETWORK_LIMITS){
  checkLimits(limits);nonnegative(valueCount,'value count');
  if(valueCount<1||valueCount>limits.maxValues)throw new RangeError('value count');
  if(!Array.isArray(permutation)||permutation.length>limits.maxWires)throw new TypeError('permutation');
  const n=permutation.length,seen=new Uint8Array(n);
  for(let d of permutation){if(!Number.isSafeInteger(d)||d<0||d>=n||seen[d])throw new RangeError('permutation');seen[d]=1;}
  if(!network||network.kind!=='sparse-equality-route-network'||network.version!==1||network.valueCount!==valueCount)throw new TypeError('network format');
  if(!Array.isArray(network.inputs)||!Array.isArray(network.outputs)||network.inputs.length!==n||network.outputs.length!==n||!Array.isArray(network.factors)||network.factors.length>limits.maxFactors)throw new TypeError('network boundary/budget');
  const external=new Map(),edges=new Map(),occ=new Map(),pins=new Map();
  function label(x){nonnegative(x,'label');if(x>=limits.maxLabels)throw new RangeError('label bound');return x;}
  function registerPort(a,side,index){label(a);if(external.has(a))throw new RangeError('duplicate boundary label');external.set(a,{side,index});}
  network.inputs.forEach((a,i)=>registerPort(a,0,i));network.outputs.forEach((a,i)=>registerPort(a,1,i));
  let entries=0;
  function touch(a){label(a);occ.set(a,(occ.get(a)||0)+1);if(occ.get(a)>2)throw new RangeError('label incidence');if(!edges.has(a))edges.set(a,[]);}
  for(let f of network.factors){
    if(!f||!Array.isArray(f.labels)||!Array.isArray(f.shape)||!Array.isArray(f.entries)||(f.labels.length!==1&&f.labels.length!==2)||f.shape.length!==f.labels.length||f.shape.some(d=>d!==valueCount))throw new TypeError('factor axes');
    entries=add(entries,f.entries.length,'entry count');if(entries>limits.maxEntries)throw new RangeError('entry budget');
    const [a,b]=f.labels;
    if(f.labels.length===1){
      touch(a);if(f.entries.length!==1||!f.entries[0]||f.entries[0].value!==1||!Array.isArray(f.entries[0].indices)||f.entries[0].indices.length!==1||f.entries[0].indices[0]!==0)throw new RangeError('pin factor');
      pins.set(a,(pins.get(a)||0)+1);
    }else{
      if(a===b||f.entries.length!==valueCount)throw new RangeError('equality factor');
      touch(a);touch(b);
      for(let i=0;i<valueCount;i++){
        const e=f.entries[i];if(!e||e.value!==1||!Array.isArray(e.indices)||e.indices.length!==2||e.indices[0]!==i||e.indices[1]!==i)throw new RangeError('noncanonical equality entries');
      }
      edges.get(a).push(b);edges.get(b).push(a);
    }
  }
  for(let a of external.keys())if(occ.get(a)!==1||pins.has(a))throw new RangeError('external incidence');
  for(let [a,count] of occ)if(count!==(external.has(a)?1:2))throw new RangeError('internal incidence');
  const visited=new Set(),actual=Array(n);let components=0;
  for(let root of edges.keys())if(!visited.has(root)){
    components++;const stack=[root],ports=[],fixed=[];visited.add(root);
    while(stack.length){let a=stack.pop();if(external.has(a))ports.push(external.get(a));for(let i=0;i<(pins.get(a)||0);i++)fixed.push(a);
      for(let b of edges.get(a))if(!visited.has(b)){visited.add(b);stack.push(b);}}
    if(ports.length===2&&fixed.length===0){
      if(ports[0].side===ports[1].side)throw new RangeError('boundary path endpoints');
      let input=ports.find(x=>x.side===0),out=ports.find(x=>x.side===1);actual[input.index]=out.index;
    }else if(ports.length!==0||fixed.length!==2)throw new RangeError('free cycle or mismatched component');
  }
  if(actual.some((v,i)=>v!==permutation[i])||Array.from({length:n},(_,i)=>actual[i]).some((v,i)=>v!==permutation[i]))return false;
  return {labels:occ.size,factors:network.factors.length,entries,components};
}
module.exports={DEFAULT_NETWORK_LIMITS,compileRouteNetwork,verifyRouteNetwork};
