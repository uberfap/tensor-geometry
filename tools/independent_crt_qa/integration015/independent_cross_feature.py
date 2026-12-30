"""Cross-feature exact oracle: determinant support by enumerating every nonzero Leibniz term."""
from fractions import Fraction as Q
from itertools import permutations
from math import gcd,lcm,prod
from random import Random
from pathlib import Path
import sys
r=Random(170300150)
def det(a):
 n=len(a)
 return sum((-1)**sum(p[i]>p[j]for i in range(n)for j in range(i+1,n))*prod(a[i][p[i]]for i in range(n))for p in permutations(range(n)))
def flat(a):return [v for row in a for v in row]
def enc(v):return ','.join(map(str,v))
def rat(v):v=Q(v);return f'{v.numerator}/{v.denominator}'
def qenc(v):return enc(map(rat,v))
def clear(row):
 g=gcd(*(a.numerator for a in row));L=lcm(*(a.denominator for a in row))
 if g==0:return Q(1),[0]*len(row)
 return Q(g,L),[int(a*L/g)for a in row]
def gen():
 out=[];counts=[0]*5
 for case in range(220):
  n=1+case%5; k=2; mode=case//5%8
  if mode==0:a=[[Q(r.randint(-6,6),r.choice([1,2,3,5,7]))for j in range(n)]for i in range(n)]
  elif mode==1:a=[[Q(r.choice([0,0,0,-1,1,7]),r.choice([1,3,17]))for j in range(n)]for i in range(n)]
  elif mode==2:a=[[Q(r.choice([-3,-1,1,5]),r.choice([1,3,7]))if i==j else Q(r.choice([0,-3,1,5]),r.choice([1,13,17]))if i<j else Q(0) for j in range(n)]for i in range(n)]
  elif mode==3:a=[[Q(r.choice([-2,-1,0,1,2]),r.choice([1,7]))if i//2==j//2 or i//2<j//2 else Q(0)for j in range(n)]for i in range(n)]
  elif mode==4:
   a=[[Q(r.randint(-2,2),r.choice([1,2,3]))for j in range(n)]for i in range(n)]
   if n>1:a[-1]=list(a[0])
   else:a[0]=[Q(0)]
  elif mode==5:
   a=[[Q(r.choice([-1,1,3]),r.choice([1,2,3,5])) if ((i<2 and j==0)or(i>=2 and j>0)) else Q(0) for j in range(n)]for i in range(n)]
  elif mode==6:a=[[Q(r.choice([-1,1,3]),r.choice([1,3,7]))if i==j else Q(0)for j in range(n)]for i in range(n)]
  else:a=[[Q(r.choice([-1,0,1,2]),r.choice([1,3,7]))if (i+j)%2==0 else Q(0)for j in range(n)]for i in range(n)]
  rp=list(range(n));cp=list(range(n));r.shuffle(rp);r.shuffle(cp);a=[[a[i][j]for j in cp]for i in rp]
  # Row scaling with intentionally reciprocal large values, including negative row flips.
  scales=[Q(2**89+7,2**61-1),Q(2**61-1,2**89+7),Q(-3,19),Q(1),Q(11)]
  a=[[v*(Q(2**89+7,3) if case>=180 else scales[(case+i)%5])for v in row]for i,row in enumerate(a)]
  x=[[Q(r.choice([-5,-1,0,1,2]),r.choice([1,2,3,7]))for j in range(k)]for i in range(n)]
  b=[[sum(a[i][j]*x[j][col]for j in range(n))for col in range(k)]for i in range(n)]
  allowed=[set()for _ in range(n)]
  for p in permutations(range(n)):
   if all(a[i][p[i]]for i in range(n)):
    for i,j in enumerate(p):allowed[i].add(j)
  d=det(a);ds=[];aa=[]
  for i,row in enumerate(a):
   s,v=clear([v if j in allowed[i]else Q(0)for j,v in enumerate(row)]);ds.append(s);aa.append(v)
  dp=det(aa);assert Q(dp)*prod(ds)==d
  rs=[];ac=[];bc=[]
  for row,rhs in zip(a,b):
   s,v=clear(row+rhs);rs.append(s);ac.append(v[:n]);bc.append(v[n:])
  dc=det(ac); assert Q(dc)*prod(rs)==d
  counts[0]+=bool(d);counts[1]+=not any(allowed);counts[2]+=any(allowed)and not d;counts[3]+=any(v and j not in allowed[i]for i,row in enumerate(a)for j,v in enumerate(row));counts[4]+=max(abs(d.numerator).bit_length(),d.denominator.bit_length())>127 if isinstance(d,Q) else abs(d).bit_length()>127
  out.append('|'.join([str(n),str(k),qenc(flat(a)),qenc(flat(b)),qenc(flat(x)),rat(d),qenc(ds),str(dp),qenc(rs),enc(flat(ac)),enc(flat(bc)),str(dc)]))
 print(len(out),"matrices; nonsingular, structural zero, cancellation zero, removed nonzero entries, wide det",counts)
 return '\n'.join(out)+'\n'
if __name__=="__main__":Path(sys.argv[1]).write_text(gen())
