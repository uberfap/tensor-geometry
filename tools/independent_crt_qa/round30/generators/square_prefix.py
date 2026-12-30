"""Proof-driven square CRT prefix reference: determinant uniqueness + exact Cramer replay."""
from math import prod,isqrt
from random import Random
from pathlib import Path
from fractions import Fraction
def parse(x):return list(map(int,x.split(','))) if x else []
def bounds(n,k,A,B):
    rows=[[A[i*n+j] for j in range(n)]for i in range(n)]
    cols=[[A[i*n+j] for i in range(n)]for j in range(n)]
    the_old=prod(sum(map(abs,row))+max(map(abs,B[i*k:(i+1)*k]))for i,row in enumerate(rows))
    ar=[sum(map(abs,x))for x in rows];ac=[sum(map(abs,x))for x in cols]
    qr=[sum(v*v for v in x)for x in rows];qc=[sum(v*v for v in x)for x in cols]
    bc=[sum(abs(B[i*k+j])for i in range(n))for j in range(k)]
    qb=[sum(B[i*k+j]**2 for i in range(n))for j in range(k)]
    det=min(prod(ar),prod(ac),isqrt(prod(qr)),isqrt(prod(qc)))
    cb=[]
    for j in range(n):
      for l in range(k):
        cb.append(min(prod(ac[h]for h in range(n)if h!=j)*bc[l],
                      isqrt(prod(qc[h]for h in range(n)if h!=j)*qb[l]),
                      prod(ar[i]-abs(A[i*n+j])+abs(B[i*k+l])for i in range(n)),
                      isqrt(prod(qr[i]-A[i*n+j]**2+B[i*k+l]**2 for i in range(n)))))
    return the_old,det,max([det]+cb)
def evaluate(n,k,A,B,D,N,fields):
    old,detbound,tight=bounds(n,k,A,B)
    assert D<=detbound and max([D]+list(map(abs,N)))<=tight<=old
    M=1;passes=0;po=pt=pp=None;failed=0
    for p in fields:
      if D%p==0:continue
      M*=p;passes+=1
      if po is None and M>2*old:po=passes
      if pt is None and M>2*tight:pt=passes
      if pp is None and M>2*detbound:
        # Exact det magnitude is now certified; centered residue candidate
        # can be accepted by full original-equation replay, even before
        # any a priori Cramer-wide uniqueness threshold.
        candidate=[]
        for x in N:
          r=x%M;candidate.append(r-M if 2*r>M else r)
        matches=all(sum(A[i*n+j]*candidate[j*k+l] for j in range(n))==D*B[i*k+l]for i in range(n)for l in range(k))
        if matches:
          assert candidate==N # nonsingularity forces uniqueness
          pp=passes
        else:failed+=1
      if None not in [po,pt,pp]:break
    return po,pt,pp,failed,old.bit_length(),tight.bit_length(),detbound.bit_length()
def main(path):
    totals=[0]*7;improved=[0]*2
    for line in path.read_text().splitlines():
      f=line.split('|');n,k=map(int,f[:2]);A=parse(f[2]);B=parse(f[3]);D=int(f[4]);N=parse(f[5]);p=parse(f[7])
      r=evaluate(n,k,A,B,D,N,p);assert None not in r;assert r[2]<=r[1]<=r[0]
      totals=[a+b for a,b in zip(totals,r)];improved[0]+=r[1]<r[0];improved[1]+=r[2]<r[1]
    print("240 previous exact square cases; old/tight/proof-driven passes, failed early replay attempts, aggregate old/tight/det-bound bits:",totals,"strictly shortened cases",improved)
    # Large-RHS counterfamily: diagonal matrix and >128-bit coordinate inputs.
    rng=Random(170300078)
    fields=[2,3,5,7,11,101,103,65537,2147483647,18446744073709551557,18446744073709551533,18446744073709551521,18446744073709551437,18446744073709551427,18446744073709551359,18446744073709551337,18446744073709551293,18446744073709551263]
    for n in [8,16,24,32]:
      k=12;diag=[rng.choice([1,-1,2,-2,3,5,7])for _ in range(n)]
      D=abs(prod(diag));A=[diag[i]if i==j else 0 for i in range(n)for j in range(n)]
      B=[rng.choice([-1,1])*((1<<160)+rng.randrange(100))for _ in range(n*k)]
      N=[D*B[i*k+l]//diag[i] for i in range(n) for l in range(k)]
      r=evaluate(n,k,A,B,D,N,fields);print("diagonal",n,k,r)
if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]))
