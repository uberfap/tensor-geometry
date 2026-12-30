import os
from random import Random
from math import gcd,prod
from pathlib import Path
rng=Random(182945)
M=(1<<64)-1
fields=[18446744073709551557,18446744073709551533,18446744073709551521,4294967291,65537,101,7]
out=[]
def enc(a):return ','.join(map(str,a))
for i in range(250):
 a=rng.choice([1,-1])*rng.choice([0,1,2**32-1,2**63,2**63+1,M-3,M,M-rng.randrange(100_000),rng.getrandbits(64)])
 b=rng.choice([1,2,2**32-1,2**63,2**63+1,M-4,M,M-rng.randrange(100_000),rng.getrandbits(64)|1])
 g=gcd(a,b);a//=g;b//=g
 p=[p for p in fields if b%p];assert prod(p)>2*abs(a)*b
 for order in [p,list(reversed(p))]:
  rs=[(a*pow(b,-1,q))%q for q in order]
  out.append('|'.join([str(a),str(b),enc(order),enc(rs)]))
(Path(os.environ['QA_FIXTURES_DIR']) / 'qa15_rational_wide.txt').write_text('\n'.join(out)+'\n')
print(f'{len(out)} wide fractions')
