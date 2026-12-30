from random import Random
from itertools import permutations
from math import prod
from pathlib import Path
import sys
from support_determinant import block_bound
rng=Random(17030025)
def determinant(A):
    n=len(A)
    return sum((-1)**sum(p[i]>p[j]for i in range(n)for j in range(i+1,n))*prod(A[i][p[i]]for i in range(n))for p in permutations(range(n)))
def enc(v):return ','.join(map(str,v))
def main(path):
    out=[];zero=literal=wide=zero_res=0;fields=[2,3,5,7,11,101,103,65537,2147483647,18446744073709551557,18446744073709551533,18446744073709551521,18446744073709551437,18446744073709551427,18446744073709551359,18446744073709551337,18446744073709551293,18446744073709551263]
    for case in range(160):
      n=1+case%6;mode=case//6%7;scale=[1,2**31+1,2**63-1,2**89+7][case//7%4]
      if mode==0:A=[[rng.choice([0,1,-1,2,scale,-scale])for _ in range(n)]for i in range(n)]
      elif mode==1:A=[[rng.choice([0,1,-1,2,scale,-scale])for _ in range(n)]for i in range(n)];A[0]=[0]*n
      elif mode==2:A=[[rng.choice([1,-1,2,scale,-scale])for _ in range(n)]for i in range(n)];A[-1]=list(A[0]) if n>1 else [0]
      elif mode==3:A=[[rng.choice([-1,1])*rng.choice([2,3,5,11,101,scale]) if i==j else rng.choice([0,0,1,-1,scale])if i<j else 0 for j in range(n)]for i in range(n)]
      elif mode==4:A=[[rng.choice([0,0,0,-1,1,scale])for _ in range(n)]for i in range(n)]
      elif mode==5:A=[[rng.randint(-3,3)*scale for j in range(n)]for i in range(n)]
      else:A=[[rng.randint(1,9)for _ in range(n)]for i in range(n)]
      rp=list(range(n));cp=list(range(n));rng.shuffle(rp);rng.shuffle(cp);A=[[A[i][j]for j in cp]for i in rp]
      D=determinant(A);bound=min(prod(sum(map(abs,row))for row in A),prod(sum(abs(A[i][j])for i in range(n))for j in range(n)))
      structural,components,reassembled=block_bound(n,[v for row in A for v in row]); assert reassembled==D and abs(D)<=structural<=bound;zero+=D==0;literal+=bound==0;wide+=abs(D).bit_length()>127
      for order in [fields,list(reversed(fields))]:
        M=1;good=[]
        for p in order:
          if M>2*bound:break
          M*=p;good.append(p);zero_res+=D%p==0
        assert M>2*bound
        out.append('|'.join([str(n),enc(v for row in A for v in row),str(D),str(bound),enc(order),enc(good),str(M),str(structural),str(len(components))]))
    path.write_text('\n'.join(out)+'\n');print(len(out),"exact determinant fixtures",zero,"singular matrices",literal,"literal zero row/col matrices",wide,"wide signed dets",zero_res,"valid zero modular determinant observations")
if __name__=="__main__":main(Path(sys.argv[1]))
