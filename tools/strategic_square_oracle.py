"""Deterministic independent Fraction fixtures for the opt-in strategic square solver.

Run from the crate root: python tools/strategic_square_oracle.py
"""
from random import Random
from fractions import Fraction
from math import prod
from pathlib import Path
rng=Random(153157)
fields=[2,3,5,7,11,101,103,65537,2147483647,18446744073709551557,18446744073709551533,18446744073709551521,18446744073709551437,18446744073709551427,18446744073709551359,18446744073709551337,18446744073709551293,18446744073709551263]
# Check near-u64 primes with deterministic MR independent Python.
def isprime(n):
 if n<2:return False
 d=n-1;s=0
 while d%2==0:d//=2;s+=1
 for a in [2,325,9375,28178,450775,9780504,1795265022]:
  if a%n==0:continue
  x=pow(a,d,n)
  if x in (1,n-1):continue
  for _ in range(s-1):
   x=x*x%n
   if x==n-1:break
  else:return False
 return True
fields=[p for p in fields if isprime(p)]
# Rational Gaussian elimination on full system, exact determinant.
def gauss(A,B):
 n=len(A);k=len(B[0]);Q=[[Fraction(v)for v in a+b]for a,b in zip(A,B)];D=Fraction(1)
 for j in range(n):
  piv=next(i for i in range(j,n)if Q[i][j])
  if piv!=j:Q[j],Q[piv]=Q[piv],Q[j];D=-D
  q=Q[j][j];D*=q;Q[j]=[v/q for v in Q[j]]
  for i in range(n):
   if i!=j:
    q=Q[i][j]
    Q[i]=[u-q*v for u,v in zip(Q[i],Q[j])]
 assert D.denominator==1
 X=[v*abs(D)for q in Q for v in q[n:]];assert all(v.denominator==1 for v in X)
 return int(D),list(map(int,X))
def enc(a):return ','.join(map(str,a))
def flat(a):return [v for row in a for v in row]
out=[]
for case in range(120):
 n=1+case%6;k=[1,3,8,16,24][case//6%5]
 # var per rows sparse lower triangular × upper; determinant product known.
 scale=[1,2**32-1,2**64+1,2**89+7,2**125+3][case//30]
 # ensure feasibility with 18 fields using medium scales for 6 rows
 if n>=5 and scale.bit_length()>85:scale=2**57+13
 diag=[rng.choice([-1,1])*rng.choice([1,2,3,5,11,101])*rng.choice([1,scale])for _ in range(n)]
 A=[[diag[i]if i==j else rng.choice([0,0,-1,1,scale,-scale]) if j>i else 0 for j in range(n)]for i in range(n)]
 # determinant row & col permutation sign independent.
 rp=list(range(n));cp=list(range(n));rng.shuffle(rp);rng.shuffle(cp)
 A=[[A[i][j]for j in cp]for i in rp]
 B=[[0 if j%7==0 else rng.randint(-7,7)*rng.choice([1,scale])for j in range(k)]for i in range(n)]
 D,X=gauss(A,B)
 H=prod(sum(map(abs,a))+max(map(abs,b))for a,b in zip(A,B))
 assert abs(D)<=H and all(abs(x)<=H for x in X)
 for order in [fields,list(reversed(fields))]:
  M=1;good=[];bad=[]
  for p in order:
   if D%p==0:bad.append(p);continue
   good.append(p);M*=p
   if M>2*H:break
  assert M>2*H
  out.append('|'.join([str(n),str(k),enc(flat(A)),enc(flat(B)),str(abs(D)),enc(X),str(H),enc(order),enc(good),enc(bad)]))

def parse(x):return list(map(int,x.split(','))) if x else []
def det(n,A):
    a=[[Fraction(A[i*n+j])for j in range(n)]for i in range(n)];v=Fraction(1)
    for j in range(n):
      k=next(i for i in range(j,n)if a[i][j])
      if k!=j:a[j],a[k]=a[k],a[j];v=-v
      d=a[j][j];v*=d;a[j]=[x/d for x in a[j]]
      for i in range(j+1,n):
        c=a[i][j];a[i]=[x-c*y for x,y in zip(a[i],a[j])]
    assert v.denominator==1
    return int(v)
def expect(n,k,A,B,D,N,fields):
    d=det(n,A);assert abs(d)==D;sgn=1 if d>0 else -1
    row=[sum(abs(A[i*n+j])for j in range(n))for i in range(n)]
    col=[sum(abs(A[i*n+j])for i in range(n))for j in range(n)]
    b=[sum(abs(B[i*k+j])for i in range(n))for j in range(k)]
    db=min(prod(row),prod(col));j=min(range(n),key=lambda j:col[j])
    cb=min(prod(row[i]+max(abs(B[i*k+l])for l in range(k))for i in range(n)),prod(col[h]for h in range(n)if h!=j)*max(b))
    assert abs(d)<=db and max(map(abs,N))<=cb
    M=1;good=[];skip=[];T=P=None;fails=0;attempts=0
    for p in fields:
      if D%p==0:skip.append(p);continue
      good.append(p);M*=p
      if T is None and M>2*max(db,cb):T=(list(good),list(skip))
      if P is None and M>2*db:
        attempts+=1
        cand=[]
        for x in N:
          r=(x*sgn)%M
          cand.append((r-M if 2*r>M else r)*sgn)
        ok=all(sum(A[i*n+j]*cand[j*k+l]for j in range(n))==D*B[i*k+l]for i in range(n)for l in range(k))
        if ok:assert cand==N;P=(list(good),list(skip))
        else:fails+=1
      if T and P:break
    assert T is not None and P is not None
    return db,cb,*T,*P,attempts,fails
def enc(v):return ','.join(map(str,v))
def main(raw_lines,outfile):
    lines=[]
    for line in raw_lines:
      f=line.split('|');n,k=map(int,f[:2]);A=parse(f[2]);B=parse(f[3]);D=int(f[4]);N=parse(f[5]);p=parse(f[7]);z=expect(n,k,A,B,D,N,p)
      lines.append('|'.join(f[:6]+[f[7],str(z[0]),str(z[1]),*(enc(x)for x in z[2:6]),str(z[6]),str(z[7])]))
    fields=[2,3,5,7,11,101,103,65537,2147483647,18446744073709551557,18446744073709551533,18446744073709551521,18446744073709551437,18446744073709551427,18446744073709551359,18446744073709551337,18446744073709551293,18446744073709551263]
    for n in [8,16,24,32]:
      k=12;diag=[-1 if i%2 else 1 for i in range(n)];A=[diag[i]if i==j else 0 for i in range(n)for j in range(n)];B=[(-1 if i%3 else 1)*(2**160+i)for i in range(n*k)];D=1;N=[x*diag[i//k]for i,x in enumerate(B)]
      z=expect(n,k,A,B,D,N,fields);lines.append('|'.join([str(n),str(k),enc(A),enc(B),str(D),enc(N),enc(fields),str(z[0]),str(z[1]),*(enc(x)for x in z[2:6]),str(z[6]),str(z[7])]))
    # Shard complete rows into modest reproducible fixture files.
    blocks=[]; block=""
    for line in lines:
      line += "\n"
      if block and len(block)+len(line)>95000:
        blocks.append(block);block=""
      block += line
    if block:blocks.append(block)
    for i, block in enumerate(blocks):
      outfile.with_name(f"{outfile.stem}_{i}.txt").write_text(block)
    print(len(lines),"strict and proof-driven exact strategy fixtures in",len(blocks),"shards")

if __name__=="__main__":
    main(out, Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "strategic_square_oracle.txt")
