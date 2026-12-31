'use strict';
const core=require('./core.js');
const logical=require('./logical.js');
const DEFAULT_SORT_LIMITS=Object.freeze({...core.DEFAULT_LIMITS,maxKeyDigits:4096,maxTotalKeyDigits:4000000,maxCompareDigits:50000000});
function checkBudget(keys,limits){
  if(!Array.isArray(keys)||!limits)throw new TypeError('integer keys');
  for(let name of ['maxWires','maxSwitches','maxKeyDigits','maxTotalKeyDigits','maxCompareDigits']){
    if(!Number.isSafeInteger(limits[name])||limits[name]<0)throw new RangeError(name);
  }
  if(keys.length>limits.maxWires)throw new RangeError('wire budget');
  let N=1;while(N<keys.length)N*=2;
  const depth=N===1?0:2*Math.log2(N)-1;
  if(N>limits.maxWires||!Number.isSafeInteger(depth*N/2)||depth*N/2>limits.maxSwitches)throw new RangeError('route budget');
  let total=0;
  for(let key of keys){
    if(typeof key!=='string')throw new TypeError('use canonical signed decimal string keys');
    const digits=key[0]==='-'?key.length-1:key.length;
    if(digits<1||digits>limits.maxKeyDigits||digits>limits.maxTotalKeyDigits-total)throw new RangeError('key digit budget');
    total+=digits;
    if(!/^(?:0|[1-9][0-9]*|-[1-9][0-9]*)(?![\s\S])/.test(key))throw new RangeError('noncanonical integer key');
  }
  return total;
}
// Exact comparison without narrowing to Number or allocating BigInt limbs.
function compareKey(a,b){
  const negA=a[0]==='-',negB=b[0]==='-';
  if(negA!==negB)return negA?-1:1;
  const sign=negA?-1:1;
  if(a.length!==b.length)return a.length<b.length?-sign:sign;
  if(a===b)return 0;
  return a<b?-sign:sign; // ASCII digits, minus sign common for negative keys
}
function countedComparator(keys,limit){
  let spent=0;
  return {
    compare(i,j){
      const cost=keys[i].length+keys[j].length;
      if(cost>limit-spent)throw new RangeError('comparison digit budget');
      spent+=cost;
      const v=compareKey(keys[i],keys[j]);
      return v||i-j;
    },
    spent(){return spent;}
  };
}
// Stable order is a total order on (known key,input index). The permutation
// routing topology is fixed; this is not an oblivious unknown-key sorter.
function stableSortRoute(keys,limits=DEFAULT_SORT_LIMITS){
  const totalKeyDigits=checkBudget(keys,limits),cmp=countedComparator(keys,limits.maxCompareDigits);
  const n=keys.length;
  let order=Array.from({length:n},(_,i)=>i),tmp=Array(n);
  for(let width=1;width<n;width*=2){
    for(let start=0;start<n;start+=2*width){
      let left=start,right=Math.min(start+width,n),end=Math.min(start+2*width,n),mid=right,at=start;
      while(left<mid&&right<end)tmp[at++]=cmp.compare(order[left],order[right])<=0?order[left++]:order[right++];
      while(left<mid)tmp[at++]=order[left++];
      while(right<end)tmp[at++]=order[right++];
    }
    [order,tmp]=[tmp,order];
  }
  const permutation=Array(n);order.forEach((input,output)=>{permutation[input]=output;});
  return {certificate:{kind:'benes-stable-sort',version:1,route:logical.routePermutation(permutation,limits)},
    usage:{totalKeyDigits,comparisonDigits:cmp.spent()}};
}
function verifiedOrder(keys,certificate,limits=DEFAULT_SORT_LIMITS){
  const totalKeyDigits=checkBudget(keys,limits);
  if(!certificate||certificate.kind!=='benes-stable-sort'||certificate.version!==1)throw new TypeError('sort format');
  if(!certificate.route||certificate.route.logicalWires!==keys.length)throw new RangeError('key/route length mismatch');
  const permutation=logical.replayLogical(certificate.route,limits),order=Array(keys.length);
  permutation.forEach((out,input)=>{order[out]=input;});
  const cmp=countedComparator(keys,limits.maxCompareDigits);
  for(let i=1;i<order.length;i++)if(cmp.compare(order[i-1],order[i])>=0)throw new RangeError('not a stable sort of requested keys');
  return {order,usage:{totalKeyDigits,comparisonDigits:cmp.spent()}};
}
function applyVerifiedSort(keys,payload,certificate,limits=DEFAULT_SORT_LIMITS){
  if(!Array.isArray(payload)||!Array.isArray(keys)||payload.length!==keys.length)throw new TypeError('payload shape');
  const {order,usage}=verifiedOrder(keys,certificate,limits);
  return {keys:order.map(i=>keys[i]),payload:order.map(i=>payload[i]),order,usage};
}
module.exports={DEFAULT_SORT_LIMITS,stableSortRoute,verifiedOrder,applyVerifiedSort};
