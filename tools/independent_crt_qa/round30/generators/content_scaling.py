"""Exact factor-content extraction, cross-cancellation and bound impact oracle."""
from fractions import Fraction
from math import gcd,lcm,prod
from random import Random
from itertools import product
from functools import reduce
from frobenius_bound import cases,bound_stats
def factor(f):
    scale=lcm(*(q.denominator for q in f))
    n=[q.numerator*(scale//q.denominator)for q in f]
    if not any(n):return scale,0,n
    c=gcd(*n);assert c>0 and gcd(c,scale)==1
    primitive=[v//c for v in n];assert gcd(*primitive)==1
    assert [Fraction(v*c,scale)for v in primitive]==f
    return scale,c,primitive
def cancel_all(cs,ds):
    # All pairwise cross-cancellation before products; no transient common denominator.
    cs=list(cs);ds=list(ds)
    for i,c in enumerate(cs):
      for j,d in enumerate(ds):
        g=gcd(c,d);c//=g;ds[j]//=g
      cs[i]=c
    A=prod(cs);B=prod(ds)
    assert gcd(A,B)==1
    return A,B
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
def stats():
    rng=Random(170291);graphs=0;coords=0;strict=0;old_bits=new_bits=0;denbits=0;newdenbits=0
    for labs,dims,ints in list(cases())[:240]:
      rational=[]
      for k,values in enumerate(ints):
        # Widely separated common contents; mixed reduced denominators.
        multiplier=Fraction(rng.choice([1,1,2**61-1,2**127-1]),rng.choice([1,1,101,2**89-1]))
        rational.append([Fraction(v,rng.choice([1,2,3,5,7,101,2**32-1]))*multiplier for v in values])
      fs=[factor(f)for f in rational];out=contract(labs,dims,rational)
      if any(c==0 for L,c,A in fs):assert not any(out);continue
      L=[x[0]for x in fs];C=[x[1]for x in fs];A=[x[2]for x in fs]
      a,b=cancel_all(C,L);assert Fraction(a,b)==Fraction(prod(C),prod(L))
      primitive=contract(labs,dims,A);assert [Fraction(v*a,b)for v in primitive]==out
      cleared=[[c*v for v in a]for c,a in zip(C,A)]
      _,old,_=bound_stats(labs,dims,cleared);_,new,_=bound_stats(labs,dims,A)
      assert old==prod(C)*new
      graphs+=1;coords+=len(out);strict+=new<old;old_bits+=old.bit_length();new_bits+=new.bit_length();denbits+=prod(L).bit_length();newdenbits+=b.bit_length()
    print("nonzero-factor networks/coordinates/content reduces bound/cumulative old/new bound bits/product and canceled denominator bits",graphs,coords,strict,old_bits,new_bits,denbits,newdenbits)
    X=2**127-1
    gs=[factor([Fraction(X)])for _ in range(10)]+[factor([Fraction(1,X)])for _ in range(10)]
    a,b=cancel_all([g[1]for g in gs],[g[0]for g in gs])
    assert (a,b)==(1,1)
    print("20 scalar factors, primitive exact output1, uncanceled numerator/denominator bit length",pow(X,10).bit_length(),"canonical reduced1/1",a,b)
if __name__=="__main__":stats()
