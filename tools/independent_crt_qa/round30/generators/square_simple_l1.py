"""Linear preprocessing common bound: determinant and all Cramer minors."""
from math import prod
from pathlib import Path
from square_prefix import parse,bounds
def passes(D,H,fields):
    M=1;i=0
    for p in fields:
      if D%p==0:continue
      M*=p;i+=1
      if M>2*H:return i
    return None
def simple(n,k,A,B):
    row=[sum(abs(A[i*n+j])for j in range(n))for i in range(n)]
    col=[sum(abs(A[i*n+j])for i in range(n))for j in range(n)]
    rhs=[sum(abs(B[i*k+j])for i in range(n))for j in range(k)]
    j=min(range(n),key=lambda j:col[j])
    det=min(prod(row),prod(col))
    cr=prod(col[h]for h in range(n)if h!=j)*max(rhs)
    old=prod(row[i]+max(abs(B[i*k+j])for j in range(k))for i in range(n))
    if min(col)==0:raise ValueError("singular literal zero column")
    return min(old,max(det,cr))
def main(path):
    counts=[0]*4;wins=[0]*3
    for line in path.read_text().splitlines():
      f=line.split('|');n,k=map(int,f[:2]);A=parse(f[2]);B=parse(f[3]);D=int(f[4]);N=parse(f[5]);p=parse(f[7])
      old,det,tight=bounds(n,k,A,B)
      l=simple(n,k,A,B)
      r=[passes(D,x,p)for x in [old,l,min(l,tight),max([D]+list(map(abs,N)))]]
      assert None not in r and r[3]<=r[2]<=r[1]<=r[0] and max([D]+list(map(abs,N)))<=l
      counts=[a+b for a,b in zip(counts,r)]
      for i in range(3):wins[i]+=r[i+1]<r[i]
    print("240 old/simple linear L1/full Hadamard/ideal exact max passes",counts,"strict improvements",wins)
    for n in [8,16,24,32]:
      k=12;A=[1 if i==j else 0 for i in range(n)for j in range(n)];B=[2**160+1]*(n*k)
      l=simple(n,k,A,B);old,_,tight=bounds(n,k,A,B)
      print("identity",n,"old/simple/full bits",old.bit_length(),l.bit_length(),tight.bit_length())
if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]))
