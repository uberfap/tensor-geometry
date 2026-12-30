import os
from random import Random
from fractions import Fraction
from itertools import permutations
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
(Path(os.environ['QA_FIXTURES_DIR']) / 'qa15_square.txt').write_text('\n'.join(out)+'\n')
print(f'{len(out)} exact independent Fraction fixtures, {sum(int(x.split("|")[0])*int(x.split("|")[1])for x in out)} Cramer coordinates')
