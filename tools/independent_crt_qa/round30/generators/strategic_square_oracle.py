"""Exact strategy expected bounds, signed CRT prefixes and proof-driven replay."""
from fractions import Fraction
from math import prod
from pathlib import Path
import sys
from square_prefix import parse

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
def main(infile,outfile):
    lines=[]
    for line in infile.read_text().splitlines():
      f=line.split('|');n,k=map(int,f[:2]);A=parse(f[2]);B=parse(f[3]);D=int(f[4]);N=parse(f[5]);p=parse(f[7]);z=expect(n,k,A,B,D,N,p)
      lines.append('|'.join(f[:6]+[f[7],str(z[0]),str(z[1]),*(enc(x)for x in z[2:6]),str(z[6]),str(z[7])]))
    fields=[2,3,5,7,11,101,103,65537,2147483647,18446744073709551557,18446744073709551533,18446744073709551521,18446744073709551437,18446744073709551427,18446744073709551359,18446744073709551337,18446744073709551293,18446744073709551263]
    for n in [8,16,24,32]:
      k=12;diag=[-1 if i%2 else 1 for i in range(n)];A=[diag[i]if i==j else 0 for i in range(n)for j in range(n)];B=[(-1 if i%3 else 1)*(2**160+i)for i in range(n*k)];D=1;N=[x*diag[i//k]for i,x in enumerate(B)]
      z=expect(n,k,A,B,D,N,fields);lines.append('|'.join([str(n),str(k),enc(A),enc(B),str(D),enc(N),enc(fields),str(z[0]),str(z[1]),*(enc(x)for x in z[2:6]),str(z[6]),str(z[7])]))
    outfile.write_text('\n'.join(lines)+'\n');print(len(lines),"strict and proof-driven exact strategy fixtures")
if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
