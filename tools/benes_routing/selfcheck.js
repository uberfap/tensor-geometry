'use strict';
const core=require('./core.js'), logical=require('./logical.js'), sort=require('./stable_sort.js'), routeNet=require('./sparse_route_network.js'), circuitNet=require('./boolean_circuit.js');
function assert(ok,msg){if(!ok)throw Error(msg);}
function equal(a,b,msg){assert(JSON.stringify(a)===JSON.stringify(b),msg);}
function rejects(fn){let pass=false;try{pass=fn()===false;}catch(_){pass=true;}assert(pass,'expected rejection');}
function range(n){return Array.from({length:n},(_,i)=>i);}
function permutations(n,visit){let a=range(n);function rec(j){if(j===n){visit(a.slice());return;}for(let i=j;i<n;i++){[a[j],a[i]]=[a[i],a[j]];rec(j+1);[a[j],a[i]]=[a[i],a[j]];}}rec(0);}
function tuples(n,d){let out=[];function go(a){if(a.length===n){out.push(a);return;}for(let i=0;i<d;i++)go([...a,i]);}go([]);return out;}
function random(seed=0x9e3779b9){return ()=>{seed^=seed<<13;seed^=seed>>>17;seed^=seed<<5;return seed>>>0;};}
function shuffled(n,rng){let p=range(n);for(let i=n-1;i>0;i--){let j=rng()%(i+1);[p[i],p[j]]=[p[j],p[i]];}return p;}
function exactSmallCoefficient(net,input,out){
  // Independent finite support join. It doesn't inspect gate annotations,
  // route topology, or factor kinds; it enumerates all compatible tuples.
  const env=new Map();net.inputs.forEach((a,i)=>env.set(a,input[i]));net.outputs.forEach((a,i)=>env.set(a,out[i]));
  const pending=net.factors.map((_,i)=>i);let calls=0;
  function rec(){
    if(++calls>1000000)throw Error('small contraction budget');
    if(!pending.length)return 1;
    let at=0,max=-1;pending.forEach((idx,j)=>{const count=net.factors[idx].labels.filter(l=>env.has(l)).length;if(count>max){at=j;max=count;}});
    let idx=pending.splice(at,1)[0],f=net.factors[idx],sum=0;
    for(let e of f.entries){if(f.labels.some((l,j)=>env.has(l)&&env.get(l)!==e.indices[j]))continue;
      let added=[];f.labels.forEach((l,j)=>{if(!env.has(l)){env.set(l,e.indices[j]);added.push(l);}});
      sum+=rec()*e.value;added.forEach(l=>env.delete(l));}
    pending.splice(at,0,idx);return sum;
  }return rec();
}
function coreChecks(){
  let exhaustive=0,randomCount=0;for(let n of [1,2,4,8])permutations(n,p=>{assert(core.verifyRoute(p,core.routePowerOfTwo(p)),'physical route');exhaustive++;});
  let rng=random();for(let n of [16,32,64,256,1024,4096])for(let t=0;t<40;t++){let p=shuffled(n,rng);assert(core.verifyRoute(p,core.routePowerOfTwo(p)),'random physical route');randomCount++;}
  rejects(()=>core.routePowerOfTwo([0,2,1]));rejects(()=>core.routePowerOfTwo([0,0]));rejects(()=>core.routePowerOfTwo([0,1],{maxWires:2,maxSwitches:0}));
  rejects(()=>core.replay({kind:'benes-route',version:1,wires:2,stages:[[2]]}));
  return {exhaustive,random:randomCount,rejections:4};
}
function logicalChecks(){
  let full=0,partial=0,inverse=0;
  for(let n=0;n<=7;n++)permutations(n,p=>{let cert=logical.routePermutation(p);assert(logical.verifyPermutation(p,cert),'logical route');assert(logical.verifyPermutation(p.map((_,i)=>p.indexOf(i)),logical.invertLogical(cert)),'inverse');full++;inverse++;});
  for(let n=0;n<=5;n++){function walk(i,pairs,used){if(i===n){assert(logical.verifyPartial(n,pairs,logical.routePartial(n,pairs)),'partial');partial++;return;}walk(i+1,pairs,used);for(let o=0;o<n;o++)if(!used.has(o)){used.add(o);pairs.push([i,o]);walk(i+1,pairs,used);pairs.pop();used.delete(o);}}walk(0,[],new Set());}
  let bad=[()=>logical.routePartial(3,[[0,1],[0,2]]),()=>logical.routePartial(3,[[0,1],[1,1]]),()=>logical.routePermutation([0,2]),()=>logical.routePartial(3,[[0,3]]),()=>logical.routePartial(-1,[]),()=>logical.routePartial(3,[],{maxWires:3,maxSwitches:100}),()=>logical.routePartial(3,[],{maxWires:4,maxSwitches:5}),()=>logical.replayLogical({kind:'benes-logical-route',version:1,logicalWires:3,route:core.routePowerOfTwo([0,1,3,2])})];bad.forEach(rejects);
  return {full,partial,inverse,rejections:bad.length};
}
function sortChecks(){
  let exhaustive=0,randomCount=0;
  function test(keys){const order=range(keys.length).sort((i,j)=>{const a=BigInt(keys[i]),b=BigInt(keys[j]);return a<b?-1:a>b?1:i-j;});const cert=sort.stableSortRoute(keys).certificate;const v=sort.applyVerifiedSort(keys,range(keys.length),cert);equal(v.order,order,'BigInt stable order');equal(v.payload,order,'payload');}
  const keys=['-100','-2','0','2','100'];for(let n=0;n<=6;n++){function walk(a){if(a.length===n){test(a);exhaustive++;return;}for(let k of keys)walk([...a,k]);}walk([]);}
  const rng=random();for(let n of [3,11,30,127,256])for(let t=0;t<25;t++){let ks=[];for(let i=0;i<n;i++){if(i&&rng()%3===0)ks.push(ks[rng()%i]);else{let len=1+rng()%300,base=String(1+rng()%9);for(let j=1;j<len;j++)base+=String(rng()%10);ks.push((rng()%2?'-':'')+base);}}test(ks);randomCount++;}
  let lim=sort.DEFAULT_SORT_LIMITS,bad=[()=>sort.stableSortRoute(['01']),()=>sort.stableSortRoute(['-0']),()=>sort.stableSortRoute(['1\n']),()=>sort.stableSortRoute(['']),()=>sort.stableSortRoute([1]),()=>sort.stableSortRoute(['100'],{...lim,maxKeyDigits:2}),()=>sort.stableSortRoute(['1','2'],{...lim,maxCompareDigits:1}),()=>sort.verifiedOrder(['1','1'],{kind:'benes-stable-sort',version:1,route:logical.routePermutation([1,0])}),()=>sort.verifiedOrder(['2','1'],{kind:'benes-stable-sort',version:1,route:logical.routePermutation([0,1])})];bad.forEach(rejects);
  return {exhaustive,random:randomCount,rejections:bad.length};
}
function routeNetworkChecks(){
  let networks=0,coefficients=0,randomCount=0;
  for(let n=0;n<=4;n++)permutations(n,p=>{for(let d of [1,2,3]){if(n===4&&d===3)continue;
      let net=routeNet.compileRouteNetwork(logical.routePermutation(p),d);assert(routeNet.verifyRouteNetwork(p,d,net),'network topology');networks++;
      for(let input of tuples(n,d))for(let out of tuples(n,d)){let expected=p.every((o,i)=>out[o]===input[i])?1:0;assert(exactSmallCoefficient(net,input,out)===expected,'route contraction');coefficients++;}}});
  let rng=random();for(let n of [11,33,127,256,1024])for(let t=0;t<10;t++){let p=shuffled(n,rng),net=routeNet.compileRouteNetwork(logical.routePermutation(p),1+rng()%5);assert(routeNet.verifyRouteNetwork(p,net.valueCount,net),'random network');randomCount++;}
  let good=routeNet.compileRouteNetwork(logical.routePermutation([2,0,1]),2),cp=()=>JSON.parse(JSON.stringify(good));
  let bad=[()=>routeNet.compileRouteNetwork(logical.routePermutation([0,1,2]),2,{...routeNet.DEFAULT_NETWORK_LIMITS,maxEntries:1}),()=>{let x=cp();x.factors[0].entries[0].value=2;return routeNet.verifyRouteNetwork([2,0,1],2,x);},()=>{let x=cp();x.factors[0].labels[1]=x.factors[0].labels[0];return routeNet.verifyRouteNetwork([2,0,1],2,x);},()=>{let x=cp(),f={labels:[100,101],shape:[2,2],entries:[{indices:[0,0],value:1},{indices:[1,1],value:1}]};x.factors.push(f,f);return routeNet.verifyRouteNetwork([2,0,1],2,x);},()=>{let x=cp();x.outputs.reverse();return routeNet.verifyRouteNetwork([2,0,1],2,x);},()=>routeNet.verifyRouteNetwork([0,1,2],2,good),()=>{let x=cp();delete x.factors[0].shape[0];return routeNet.verifyRouteNetwork([2,0,1],2,x);}];bad.forEach(rejects);
  return {networks,coefficients,random:randomCount,rejections:bad.length};
}
function boolOracle(c,input){
  const values=input.map(Boolean);
  for(let g of c.gates){let [x,y]=g.args.map(i=>values[i]);values.push(({ZERO:()=>false,ONE:()=>true,NOT:()=>!x,AND:()=>x&&y,OR:()=>x||y,XOR:()=>x!==y,NAND:()=>!(x&&y),NOR:()=>!(x||y),XNOR:()=>x===y})[g.op]());}
  return c.outputs.map(i=>+values[i]);
}
function availableGates(n){let out=[{op:'ZERO',args:[]},{op:'ONE',args:[]}];for(let i=0;i<n;i++){out.push({op:'NOT',args:[i]});for(let j=0;j<n;j++)for(let op of ['AND','OR','XOR','NAND','NOR','XNOR'])out.push({op,args:[i,j]});}return out;}
function circuitChecks(){
  let circuits=0,coefficients=0;
  function test(c){let net=circuitNet.compileBooleanCircuit(c);circuitNet.verifyBooleanCircuit(c,net);circuits++;for(let input of tuples(c.inputs,2))for(let out of tuples(c.outputs.length,2)){let expected=boolOracle(c,input).join()===out.join()?1:0;assert(exactSmallCoefficient(net,input,out)===expected,'Boolean contraction');coefficients++;}}
  test({inputs:0,gates:[],outputs:[]});for(let n=0;n<=2;n++)for(let g of availableGates(n))for(let o=0;o<=n;o++)test({inputs:n,gates:[g],outputs:[o,n]});
  let rng=random();for(let t=0;t<200;t++){let n=rng()%4,gs=[],ng=rng()%5;for(let i=0;i<ng;i++){let opts=availableGates(n+i);gs.push(opts[rng()%opts.length]);}let outs=[],no=n+ng?rng()%4:0;for(let j=0;j<no;j++)outs.push(rng()%(n+ng));test({inputs:n,gates:gs,outputs:outs});}
  const big={inputs:1,gates:[],outputs:Array(4096).fill(0)},net=circuitNet.compileBooleanCircuit(big),bigResult=circuitNet.verifyBooleanCircuit(big,net);
  const children=new Map(net.trees[0].factorIds.map(i=>[net.factors[i].labels[0],net.factors[i].labels.slice(1)]));
  let depth=0,stack=[[net.inputs[0],0]];while(stack.length){let [w,d]=stack.pop();depth=Math.max(depth,d);for(let a of children.get(w)||[])stack.push([a,d+1]);}assert(depth===12,'balanced fanout');
  let c={inputs:2,gates:[{op:'XOR',args:[0,1]},{op:'AND',args:[2,2]}],outputs:[3,2,3]},good=circuitNet.compileBooleanCircuit(c),cp=()=>JSON.parse(JSON.stringify(good));
  let bad=[()=>circuitNet.compileBooleanCircuit({inputs:1,gates:[{op:'NOT',args:[1]}],outputs:[1]}),()=>circuitNet.compileBooleanCircuit({inputs:0,gates:[],outputs:[0]}),()=>circuitNet.compileBooleanCircuit({inputs:1,gates:[{op:'toString',args:[]}],outputs:[]}),()=>circuitNet.compileBooleanCircuit(c,{...circuitNet.DEFAULT_CIRCUIT_LIMITS,maxEntries:1}),()=>{let x=cp();x.outputs[0]=x.outputs[1];circuitNet.verifyBooleanCircuit(c,x);},()=>{let x=cp();x.gateFactorIds[1]=x.gateFactorIds[0];circuitNet.verifyBooleanCircuit(c,x);},()=>{let x=cp();x.factors[x.gateFactorIds[0]].entries[0].indices[2]=1;circuitNet.verifyBooleanCircuit(c,x);},()=>{let x=cp();x.trees[0].root=x.trees[1].root;circuitNet.verifyBooleanCircuit(c,x);},()=>{let x=cp();x.factors[x.trees[2].factorIds[0]].labels[1]=x.trees[2].root;circuitNet.verifyBooleanCircuit(c,x);},()=>{let x=cp();x.factors.push(x.factors[0]);circuitNet.verifyBooleanCircuit(c,x);},()=>{let x=cp();delete x.factors[x.gateFactorIds[0]].entries[0].indices[0];circuitNet.verifyBooleanCircuit(c,x);},()=>{let x=cp();delete x.factors[x.gateFactorIds[0]].shape[0];circuitNet.verifyBooleanCircuit(c,x);}];bad.forEach(rejects);
  return {circuits,coefficients,fanout:bigResult,depth,rejections:bad.length};
}
function run(){return {physical:coreChecks(),logical:logicalChecks(),sort:sortChecks(),routeNetwork:routeNetworkChecks(),circuit:circuitChecks()};}
if(require.main===module)console.log(JSON.stringify(run(),null,2));
module.exports={run};
