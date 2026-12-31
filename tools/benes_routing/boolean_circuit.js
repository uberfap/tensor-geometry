'use strict';
// Research-only sparse rank<=3 Boolean circuit network compiler.
// Every factor has canonical 0/1 entries and dimension 2 along each axis.
const DEFAULT_CIRCUIT_LIMITS=Object.freeze({maxSignals:131072,maxOutputs:131072,maxUses:1000000,maxLabels:4000000,maxFactors:4000000,maxEntries:10000000});
const ARITY=Object.freeze({ZERO:0,ONE:0,NOT:1,AND:2,OR:2,XOR:2,NAND:2,NOR:2,XNOR:2});
function checked(x,name){if(!Number.isSafeInteger(x)||x<0)throw new RangeError(name);return x;}
function add(a,b,name){let r=a+b;if(!Number.isSafeInteger(r))throw new RangeError(name);return r;}
function limitsCheck(limits){if(!limits)throw new TypeError('limits');for(let n of Object.keys(DEFAULT_CIRCUIT_LIMITS))checked(limits[n],n);}
function arity(op){if(typeof op!=='string'||!Object.hasOwn(ARITY,op))throw new RangeError('unknown Boolean gate');return ARITY[op];}
function truth(op,args){const a=args[0],b=args[1];switch(op){case'ZERO':return 0;case'ONE':return 1;case'NOT':return a^1;case'AND':return a&b;case'OR':return a|b;case'XOR':return a^b;case'NAND':return (a&b)^1;case'NOR':return (a|b)^1;case'XNOR':return (a^b)^1;default:throw new RangeError('unknown Boolean gate');}}
function analyze(circuit,limits){
  limitsCheck(limits);
  if(!circuit||!Array.isArray(circuit.gates)||!Array.isArray(circuit.outputs))throw new TypeError('circuit form');
  const n=checked(circuit.inputs,'input count'),S=add(n,circuit.gates.length,'signal count');
  if(S>limits.maxSignals||circuit.outputs.length>limits.maxOutputs)throw new RangeError('signal/output budget');
  let uses=0,labels=S,factors=circuit.gates.length,entries=0;
  // Validate all references before allocating the incidence structure.
  for(let i=0;i<circuit.gates.length;i++){
    const g=circuit.gates[i];if(!g||!Array.isArray(g.args))throw new TypeError('gate');
    const k=arity(g.op);if(g.args.length!==k)throw new RangeError('gate arity');
    for(let id of g.args){checked(id,'signal ref');if(id>=n+i)throw new RangeError('forward/cyclic reference');}
    uses=add(uses,k,'uses');entries=add(entries,2**k,'entries');
  }
  for(let id of circuit.outputs){checked(id,'output ref');if(id>=S)throw new RangeError('output ref');}
  uses=add(uses,circuit.outputs.length,'uses');if(uses>limits.maxUses)throw new RangeError('use budget');
  labels=add(labels,uses,'labels');if(labels>limits.maxLabels)throw new RangeError('label budget');
  const consumers=Array.from({length:S},()=>[]);
  circuit.gates.forEach((g,i)=>g.args.forEach((id,j)=>consumers[id].push({gate:i,arg:j})));
  circuit.outputs.forEach((id,j)=>consumers[id].push({output:j}));
  for(let u of consumers){const r=u.length,q=Math.max(1,r-1);
    factors=add(factors,q,'factor count');entries=add(entries,2*q,'entry count');labels=add(labels,Math.max(0,r-2),'label count');}
  if(labels>limits.maxLabels||factors>limits.maxFactors||entries>limits.maxEntries)throw new RangeError('network budget');
  return {n,S,consumers,labels,factors,entries,uses};
}
function truthRows(op){
  const k=arity(op),out=[];
  for(let i=0;i<2**k;i++){
    const args=Array.from({length:k},(_,j)=>Math.floor(i/2**(k-j-1))%2);
    out.push([...args,truth(op,args)]);
  }return out;
}
// Independently specified truth tables for verification, rather than regenerating
// gates using the compiler's truth() function.
const CHECK_ROWS={ZERO:[[0]],ONE:[[1]],NOT:[[0,1],[1,0]],AND:[[0,0,0],[0,1,0],[1,0,0],[1,1,1]],OR:[[0,0,0],[0,1,1],[1,0,1],[1,1,1]],XOR:[[0,0,0],[0,1,1],[1,0,1],[1,1,0]],NAND:[[0,0,1],[0,1,1],[1,0,1],[1,1,0]],NOR:[[0,0,1],[0,1,0],[1,0,0],[1,1,0]],XNOR:[[0,0,1],[0,1,0],[1,0,0],[1,1,1]]};
const TREE_ROWS={drop:[[0],[1]],id:[[0,0],[1,1]],copy:[[0,0,0],[1,1,1]]};
function factor(labels,rows){return {labels,shape:labels.map(()=>2),entries:rows.map(indices=>({indices:indices.slice(),value:1}))};}
function compileBooleanCircuit(circuit,limits=DEFAULT_CIRCUIT_LIMITS){
  const {n,S,consumers,labels,factors:fc,entries:ec}=analyze(circuit,limits);
  const factors=[],trees=[],gateFactorIds=[],inputs=Array.from({length:n},(_,i)=>i),outputs=Array(circuit.outputs.length),gateArgs=circuit.gates.map(g=>Array(g.args.length));let next=S;
  const make=(l,r)=>{const i=factors.length;factors.push(factor(l,r));return i;};
  for(let root=0;root<S;root++){
    const leaves=consumers[root].map(use=>{
      const a=next++;if(use.output!==undefined)outputs[use.output]=a;else gateArgs[use.gate][use.arg]=a;
      return a;
    });
    const ids=[];
    function build(parent,start,end){
      const size=end-start;
      if(size===0){ids.push(make([parent],TREE_ROWS.drop));return;}
      if(size===1){ids.push(make([parent,leaves[start]],TREE_ROWS.id));return;}
      const mid=start+Math.floor(size/2);
      const left=mid-start===1?leaves[start]:next++,right=end-mid===1?leaves[mid]:next++;
      ids.push(make([parent,left,right],TREE_ROWS.copy));
      if(mid-start>1)build(left,start,mid);
      if(end-mid>1)build(right,mid,end);
    }
    build(root,0,leaves.length);trees.push({root,leaves,factorIds:ids});
  }
  for(let i=0;i<circuit.gates.length;i++)gateFactorIds.push(make([...gateArgs[i],n+i],truthRows(circuit.gates[i].op)));
  if(next!==labels||factors.length!==fc||factors.reduce((s,f)=>s+f.entries.length,0)!==ec)throw Error('compiler count invariant');
  return {kind:'sparse-boolean-circuit',version:1,inputs,outputs,trees,gateFactorIds,factors};
}
// Independent trusted-circuit verifier. It checks factor entries, gate binding,
// fan-out ownership and incidence. No call to compileBooleanCircuit.
function verifyBooleanCircuit(circuit,network,limits=DEFAULT_CIRCUIT_LIMITS){
  const {n,S,consumers,labels,factors:fc,entries:ec}=analyze(circuit,limits);
  if(!network||network.kind!=='sparse-boolean-circuit'||network.version!==1||!Array.isArray(network.inputs)||network.inputs.length!==n||!Array.isArray(network.outputs)||network.outputs.length!==circuit.outputs.length||!Array.isArray(network.trees)||network.trees.length!==S||!Array.isArray(network.gateFactorIds)||network.gateFactorIds.length!==circuit.gates.length||!Array.isArray(network.factors)||network.factors.length!==fc)throw new TypeError('circuit network form');
  const assigned=new Set(),owners=new Map(),occ=new Map(),external=new Set(),gateArgs=circuit.gates.map(g=>Array(g.args.length));
  let entryCount=0;
  function label(x){checked(x,'label');if(x>=labels)throw new RangeError('label bound');return x;}
  function port(x){label(x);if(external.has(x))throw new RangeError('duplicate boundary');external.add(x);}
  for(let a of network.inputs)port(a);for(let a of network.outputs)port(a);
  function take(id,rows,expectedLabels){
    checked(id,'factor id');if(id>=fc||assigned.has(id))throw new RangeError('duplicate/out-of-range factor');
    assigned.add(id);const f=network.factors[id],r=rows[0].length;
    if(!f||!Array.isArray(f.labels)||f.labels.length!==r||new Set(f.labels).size!==r||!Array.isArray(f.shape)||f.shape.length!==r||Array.from(f.shape).some(d=>d!==2)||!Array.isArray(f.entries)||f.entries.length!==rows.length)throw new TypeError('factor axes/support');
    if(expectedLabels&&Array.from(expectedLabels).some((l,j)=>l!==f.labels[j]))throw new RangeError('gate binding');
    for(let l of f.labels){label(l);occ.set(l,(occ.get(l)||0)+1);if(occ.get(l)>2)throw new RangeError('label incidence');}
    for(let i=0;i<rows.length;i++){const e=f.entries[i];if(!e||e.value!==1||!Array.isArray(e.indices)||e.indices.length!==r||Array.from(e.indices).some((v,j)=>v!==rows[i][j]))throw new RangeError('invalid factor coefficient');}
    entryCount=add(entryCount,f.entries.length,'entry count');if(entryCount>ec)throw new RangeError('entry count');
    return f.labels;
  }
  for(let signal=0;signal<S;signal++){
    const tree=network.trees[signal],uses=consumers[signal],r=uses.length;
    if(!tree||!Array.isArray(tree.leaves)||tree.leaves.length!==r||new Set(tree.leaves).size!==r||!Array.isArray(tree.factorIds)||tree.factorIds.length!==Math.max(1,r-1))throw new TypeError('fanout certificate');
    const root=label(tree.root),leaves=new Set(Array.from(tree.leaves,label));
    if(leaves.has(root))throw new RangeError('root/leaf alias');
    if(signal<n&&network.inputs[signal]!==root)throw new RangeError('input binding');
    uses.forEach((use,j)=>{
      const a=tree.leaves[j];
      if(use.output!==undefined){if(network.outputs[use.output]!==a)throw new RangeError('output binding');}
      else gateArgs[use.gate][use.arg]=a;
    });
    function own(x){if(owners.has(x))throw new RangeError('tree alias/cycle');owners.set(x,signal);}
    if(r===0){take(tree.factorIds[0],TREE_ROWS.drop,[root]);own(root);}
    else if(r===1){take(tree.factorIds[0],TREE_ROWS.id,[root,tree.leaves[0]]);own(root);own(tree.leaves[0]);}
    else{
      const children=new Map();
      for(let id of tree.factorIds){const [p,a,b]=take(id,TREE_ROWS.copy);if(children.has(p)||leaves.has(p))throw new RangeError('multiple parents or leaf branching');children.set(p,[a,b]);}
      const stack=[root],reached=new Set();let internal=0;
      while(stack.length){let a=stack.pop();own(a);
        if(children.has(a)){internal++;for(let b of children.get(a))stack.push(b);}
        else if(leaves.has(a))reached.add(a);
        else throw new RangeError('unbound fanout leaf');
      }
      if(internal!==children.size||reached.size!==r)throw new RangeError('disconnected fanout');
    }
  }
  // Factor truth tables derived from the trusted op, not from compiler annotations.
  for(let i=0;i<circuit.gates.length;i++)take(network.gateFactorIds[i],CHECK_ROWS[circuit.gates[i].op],[...gateArgs[i],network.trees[n+i].root]);
  if(assigned.size!==fc||entryCount!==ec||owners.size!==labels||occ.size!==labels)throw new RangeError('extra/missing graph elements');
  for(let [a,count] of occ)if(count!==(external.has(a)?1:2))throw new RangeError('boundary/internal incidence');
  for(let a of external)if(occ.get(a)!==1)throw new RangeError('missing boundary');
  return {labels,factors:fc,entries:ec,signals:S};
}
module.exports={DEFAULT_CIRCUIT_LIMITS,compileBooleanCircuit,verifyBooleanCircuit};
