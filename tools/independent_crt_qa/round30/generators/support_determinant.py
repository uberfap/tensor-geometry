"""Global determinant bounds by support matching and SCC block decomposition."""
from random import Random
from fractions import Fraction
from math import prod
from pathlib import Path
from square_prefix import parse

def det(n,A):
 a=[[Fraction(A[i*n+j])for j in range(n)]for i in range(n)];v=Fraction(1)
 for j in range(n):
  piv=next((i for i in range(j,n)if a[i][j]),None)
  if piv is None:return 0
  if piv!=j:a[j],a[piv]=a[piv],a[j];v=-v
  d=a[j][j];v*=d;a[j]=[x/d for x in a[j]]
  for i in range(j+1,n):
   c=a[i][j];a[i]=[x-c*y for x,y in zip(a[i],a[j])]
 assert v.denominator==1
 return int(v)

def support_matching(n,A):
    col_to_row=[None]*n
    def visit(i,seen):
      for j in range(n):
        if not A[i*n+j] or j in seen:continue
        seen.add(j)
        if col_to_row[j] is None or visit(col_to_row[j],seen):col_to_row[j]=i;return True
      return False
    if not all(visit(i,set())for i in range(n)):return None
    match=[None]*n
    for j,i in enumerate(col_to_row):match[i]=j
    return match

def block_bound(n,A):
    match=support_matching(n,A)
    if match is None:return 0,[],0
    transformed=[[A[i*n+match[j]]for j in range(n)]for i in range(n)]
    adj=[{j for j in range(n)if transformed[i][j]!=0}for i in range(n)]
    # Independently group by mutual reachability (not optimized SCC).
    reach=[]
    for i in range(n):
      found={i};stack=[i]
      while stack:
        for j in adj[stack.pop()]:
          if j not in found:found.add(j);stack.append(j)
      reach.append(found)
    components=[];remaining=set(range(n))
    while remaining:
      i=min(remaining);c={j for j in remaining if j in reach[i]and i in reach[j]};components.append(sorted(c));remaining-=c
    factor=1;D=1
    for c in components:
      rows=prod(sum(abs(transformed[i][j])for j in c)for i in c)
      cols=prod(sum(abs(transformed[i][j])for i in c)for j in c)
      factor*=min(rows,cols)
      block=[transformed[i][j]for i in c for j in c];D*=det(len(c),block)
    sign=(-1)**sum(match[i]>match[j]for i in range(n)for j in range(i+1,n))
    return factor,components,D*sign

def full_bound(n,A):
    return min(prod(sum(abs(A[i*n+j])for j in range(n))for i in range(n)),prod(sum(abs(A[i*n+j])for i in range(n))for j in range(n)))
def main(path):
    old_cases=[(int(f[0]),parse(f[2]))for line in path.read_text().splitlines()for f in [line.split('|')]]
    r=Random(170300091);extra=[]
    for case in range(300):
      n=1+case%8;mode=case%6
      if mode==0:A=[r.choice([-4,-1,0,1,7])for _ in range(n*n)]
      elif mode==1:A=[r.choice([0,0,0,1,-1,9])for _ in range(n*n)]
      elif mode==2:A=[r.choice([-1,1,0,1000]) if i//2==j//2 or i//2<j//2 else 0 for i in range(n)for j in range(n)]
      elif mode==3:A=[r.choice([-1,1,3]) if i==j else r.choice([0,0,0,2**63]) if i<j else 0 for i in range(n)for j in range(n)]
      elif mode==4:A=[r.choice([-1,0,1,7]) if i%2==j%2 else 0 for i in range(n)for j in range(n)]
      else:A=[r.randint(-3,3)if i!=0 else 0 for i in range(n)for j in range(n)]
      rp=list(range(n));cp=list(range(n));r.shuffle(rp);r.shuffle(cp);extra.append((n,[A[i*n+j]for i in rp for j in cp]))
    for name,cases in [('old-triangular',old_cases),('diverse',extra)]:
      stats=[0]*7;bits=[]
      for n,A in cases:
        truth=det(n,A);original=full_bound(n,A);bound,components,derived=block_bound(n,A)
        assert derived==truth and abs(truth)<=bound<=original
        stats[0]+=1;stats[1]+=not components;stats[2]+=bool(components)and truth==0;stats[3]+=bound<original;stats[4]+=bool(components)and all(len(c)==1 for c in components);stats[5]+=bound==abs(truth);stats[6]+=bool(components)and len(components)>1
        bits.append(original.bit_length()-bound.bit_length())
      print(name,"cases/no matching/singular with matching/tighter/all singleton/exact magnitude/multiple SCC",stats,"aggregate bit savings",sum(bits),"largest",max(bits))
if __name__=="__main__":
 import sys
 main(Path(sys.argv[1]))
