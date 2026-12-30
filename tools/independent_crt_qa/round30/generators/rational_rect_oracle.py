from random import Random
from fractions import Fraction
from math import gcd,lcm
from pathlib import Path
import sys
rng=Random(170300078)
def rank(a):
    rows=[list(r)for r in a];m=len(rows);n=len(rows[0]);r=0
    for j in range(n):
        piv=next((i for i in range(r,m)if rows[i][j]),None)
        if piv is None:continue
        rows[r],rows[piv]=rows[piv],rows[r];d=rows[r][j];rows[r]=[v/d for v in rows[r]]
        for i in range(r+1,m):
            if rows[i][j]:
                q=rows[i][j];rows[i]=[x-q*y for x,y in zip(rows[i],rows[r])]
        r+=1
        if r==m:break
    return r
def rat(v):return f'{v.numerator}/{v.denominator}'
def enc(v):return ','.join(map(str,v))
def flat(a):return [v for row in a for v in row]
def main(path):
    out=[];consistent=0;wide=0;rank0=0;rhs0=0
    for case in range(160):
        m=1+case%5;n=1+(case//5)%5;k=[0,1,2,3,4][(case//11)%5]
        r=case%(min(m,n)+1)
        # Exact low-rank A by product with rational row/column scalings.
        u=[[rng.randint(-3,3)for _ in range(r)]for _ in range(m)]
        v=[[rng.randint(-3,3)for _ in range(n)]for _ in range(r)]
        rs=[Fraction(rng.choice([1,-1,2**63-1,2**95-1]),rng.choice([1,3,5,101,2**31-1]))for _ in range(m)]
        cs=[Fraction(rng.choice([1,-1,2**32-1]),rng.choice([1,2,3,7,2**41-1]))for _ in range(n)]
        A=[[sum(u[i][s]*v[s][j]for s in range(r))*rs[i]*cs[j]for j in range(n)]for i in range(m)]
        q=[Fraction(rng.randint(-3,3),rng.choice([1,2,3,5,7,2**37-1]))for _ in range(n)]
        B=[[sum(A[i][l]*q[l]for l in range(n)) if j%3==0 else Fraction(rng.randint(-3,3),rng.choice([1,11,101,2**61-1])) if j%3==1 else Fraction(0) for j in range(k)]for i in range(m)]
        ra=rank(A);rank0+=ra==0;rhs0+=k==0
        con=[int(rank([row+[B[i][j]]for i,row in enumerate(A)])==ra)for j in range(k)]
        scales=[];aa=[];bb=[]
        for a,b in zip(A,B):
          z=a+b;L=lcm(*(x.denominator for x in z));c=gcd(*(x.numerator for x in z))
          if c==0:c=L=1
          s=Fraction(c,L);p=[int(x/s)for x in z];assert all(Fraction(v)*s==x for v,x in zip(p,z));assert not any(p)or gcd(*p)==1
          scales.append(s);aa.append(p[:n]);bb.append(p[n:])
        out.append('|'.join([str(m),str(n),str(k),enc(rat(x)for x in flat(A)),enc(rat(x)for x in flat(B)),enc(rat(x)for x in scales),enc(flat(aa)),enc(flat(bb)),str(ra),enc(con)]))
        consistent+=sum(con);wide+=sum(max(abs(x.numerator).bit_length(),x.denominator.bit_length())>127 for x in flat(A)+flat(B))
    path.write_text('\n'.join(out)+'\n');print(f'{len(out)} rational affine systems, {consistent} consistent RHS, {rank0} rank zero, {rhs0} RHS-free, {wide} wide input fractions')
if __name__=="__main__":main(Path(sys.argv[1]))
