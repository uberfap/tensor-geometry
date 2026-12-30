"""Generate deterministic mixed-storage rational network fixtures by full assignment."""
from fractions import Fraction
from random import Random
from math import gcd,lcm,prod
from itertools import product
from frobenius_bound import cases
from content_scaling import factor,contract

def enc(v):return ','.join(map(str,v))
def rows(v):return ';'.join(map(enc,v))
def rat(v):return f'{v.numerator}/{v.denominator}'
def rat_raw(v,flip):return f'{-v.numerator}/{-v.denominator}' if flip else rat(v)

def oriented_bound(labs,dims,data):
    counted={j:sum(j in l for l in labs)for j in dims}
    vals=[]
    for reverse in [False,True]:
      own={j:[i for i,l in enumerate(labs) if j in l][int(reverse)] for j,c in counted.items() if c==2}
      answer=1
      for i,l in enumerate(labs):
        groups={};o=[k for k,j in enumerate(l)if own.get(j)==i]
        for c,v in zip(product(*(range(dims[j])for j in l)),data[i]):
          key=tuple(c[k]for k in o);groups[key]=max(abs(v),groups.get(key,0))
        answer*=sum(groups.values())
      vals.append(answer)
    return min(vals)

def generate():
    rng=Random(17029133);out=[]
    for case,(labs,dims,ints) in enumerate(cases()):
      if case>=192:break
      # More than one input storage in almost every multi-factor fixture.
      modes=[(case+k)%4 for k in range(len(labs))]
      data=[]
      for i,(v,mode) in enumerate(zip(ints,modes)):
        scale=rng.choice([1,1,2**61-1,2**127-1])
        if mode<2:
          f=[Fraction(x*scale) for x in v]
        else:
          divisor=rng.choice([1,101,2**63-1,2**89-1])
          factors=[1,2,3,5,7,101,2**16,3**9]
          f=[Fraction(x*scale,divisor*rng.choice(factors)) for x in v]
        data.append(f)
      yield modes,labs,dims,data
    # Core denominator/content cancellation cases, not just small random systems.
    X=2**127-1
    yield [0]*10+[2]*10,[[]for _ in range(20)],{},[[Fraction(X)]for _ in range(10)]+[[Fraction(1,X)]for _ in range(10)]
    yield [2,3],[[17],[17]],{17:2},[[Fraction(1,2),Fraction(1,2)],[Fraction(1,3),Fraction(-1,3)]]
    yield [3,0],[[17],[17]],{17:3},[[Fraction(35,6),Fraction(-14,6),Fraction(0)],[Fraction(14),Fraction(-35),Fraction(1)]]
    yield [0,2,1,3],[[],[],[],[]],{},[[Fraction(-X)],[Fraction(1,X)],[Fraction(X)],[Fraction(-1,X)]]
    yield [2,3],[[],[]],{},[[Fraction(0)],[Fraction(1,2**89-1)]]
    # Nonzero factors with zero contraction despite nonzero scalar scales.
    yield [2,1],[[1],[1]],{1:2},[[Fraction(1,2),Fraction(0)],[Fraction(0),Fraction(7)]]

def main(path):
    lines=[];wide=zero=cancel=coords=0;modes_count=[0]*4
    for case,(modes,labs,dims,data) in enumerate(generate()):
      for t in modes:modes_count[t]+=1
      out=contract(labs,dims,data);factors=[factor(x)for x in data]
      if any(c==0 for L,c,P in factors):
        assert not any(out);scales=[Fraction(1)]*len(labs);primitive=[0]*len(out);bound=0;zero+=1
      else:
        scales=[Fraction(c,L)for L,c,P in factors];p=[P for L,c,P in factors]
        primitive=contract(labs,dims,p);mul=prod(scales);assert [v*mul for v in primitive]==out
        bound=oriented_bound(labs,dims,p);assert all(abs(v)<=bound for v in primitive)
        cancel+=not any(out)
      labels=sorted(j for j in dims if sum(j in l for l in labs)==1)
      extents=[dims[j]for j in labels]
      pairs=[];acc=0
      for i in range(1,len(labs)):pairs.append([i,acc]if i%2 else [acc,i]);acc=len(labs)+i-1
      coord=0
      raw=[]
      for mode,values in zip(modes,data):
        r=[]
        for v in values:
          r.append(str(v.numerator) if mode<2 else rat_raw(v,(coord+case)%7==0));coord+=1
        raw.append(r)
      lines.append('|'.join([enc(dims),enc(dims.values()),rows(labs),rows([[dims[j]for j in l]for l in labs]),enc(modes),rows(raw),enc(labels),enc(extents),enc(rat(v)for v in out),enc(rat(v)for v in scales),enc(primitive),str(bound),rows(pairs)]))
      coords+=len(out);wide+=sum(max(abs(v.numerator).bit_length(),v.denominator.bit_length())>127 for v in out)
    path.write_text('\n'.join(lines)+'\n')
    print(f'{len(lines)} mixed exact rational graphs, {coords} outputs ({wide} >127bit numerator/denominator), {zero} literal-zero factors, {cancel} nonzero-factor cancellations, factor mode counts {modes_count}')

if __name__=="__main__":
    from pathlib import Path
    import sys
    main(Path(sys.argv[1]))
