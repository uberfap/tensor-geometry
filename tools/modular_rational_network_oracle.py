#!/usr/bin/env python3
"""Independent full-assignment mixed rational CRT oracle.
Adapted from the independently developed #294 QA fixtures. No production
contraction code or CRT algorithms are used to generate expected values.
"""
from fractions import Fraction
from random import Random
from math import gcd,lcm,prod
from itertools import product
from pathlib import Path
import argparse

def cases():
    rng=Random(170101)
    # Supplement the former audit's existing graph fixtures with structurally
    # broader weighted graphs and concentrated coefficient distributions.
    for case in range(420):
        n=1+case%6;labels=[[]for i in range(n)];dims={}
        def edge(i,j=None):
            lab=11+17*len(dims);dims[lab]=rng.choice([1,2,2,3]);labels[i].append(lab)
            if j is not None:labels[j].append(lab)
        for i in range(n-1):
            if case%7!=4 or i%2==0:edge(i,i+1)
        if n>2 and case%5==0:edge(0,n-1)
        if n>1 and case%5==1:edge(0,1)
        for i in range(n):
            if (i+case)%3==0:edge(i)
            rng.shuffle(labels[i])
        scale=[1,2**31,2**63+1,2**125-1,2**161+101][case//6%5]
        data=[]
        for i,labs in enumerate(labels):
            size=prod(dims[j]for j in labs)
            mode=(case+i)%7
            if mode==0:v=[scale]*size
            elif mode==1:v=[rng.choice([0,0,1,-1,scale,-scale])for _ in range(size)]
            elif mode==2:v=[rng.choice([-1,1])for _ in range(size)];v[rng.randrange(size)]=scale
            elif mode==3:v=[rng.choice([0,0,0,scale,-scale])for _ in range(size)]
            elif mode==4:v=[rng.randint(-5,5)*scale for _ in range(size)]
            elif mode==5:v=[(-1)**j*(scale+j) for j in range(size)]
            else:v=[rng.randint(-20,20)for _ in range(size)]
            data.append(v)
        yield labels,dims,data

def factor(f):
    scale=lcm(*(q.denominator for q in f))
    n=[q.numerator*(scale//q.denominator)for q in f]
    if not any(n):return scale,0,n
    c=gcd(*n);assert c>0 and gcd(c,scale)==1
    primitive=[v//c for v in n];assert gcd(*primitive)==1
    assert [Fraction(v*c,scale)for v in primitive]==f
    return scale,c,primitive
def contract(labs,dims,data):
    used={j:sum(j in l for l in labs)for j in dims}
    opens=sorted(j for j in dims if used[j]==1);closed=sorted(j for j in dims if used[j]==2)
    dics=[dict(zip(product(*(range(dims[j])for j in l)),v))for l,v in zip(labs,data)]
    out=[]
    for o in product(*(range(dims[j])for j in opens)):
      os=dict(zip(opens,o));s=0
      for c in product(*(range(dims[j])for j in closed)):
        a=os|dict(zip(closed,c));s+=prod(d[tuple(a[j]for j in l)]for d,l in zip(dics,labs))
      out.append(s)
    return out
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
      if case>=96:break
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

def main(path,check):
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
    text='\n'.join(lines)+'\n'
    if check:assert path.read_text()==text,'fixture regeneration mismatch'
    else:path.write_text(text)
    print(f'{len(lines)} mixed exact rational graphs, {coords} outputs ({wide} >127bit numerator/denominator), {zero} literal-zero factors, {cancel} nonzero-factor cancellations, factor mode counts {modes_count}')


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    main(Path(__file__).resolve().parents[1]/"tests"/"fixtures"/"modular_rational_network.txt",args.check)
