import os
from random import Random
from math import isqrt
from pathlib import Path
rng=Random(513912)
def prime(n):
 if n<2:return False
 if n<10000:return all(n%d for d in range(2,isqrt(n)+1))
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
vals=list(range(1000))+[2**64-1-i for i in range(1000)]+[2**32-1+i for i in range(-400,401)]
vals += [rng.getrandbits(64)|1 for _ in range(1000)]
vals += [rng.randrange(2**30,2**32)*rng.randrange(2**30,2**32) for _ in range(1000)]
vals += [341,561,1105,1729,2465,2821,6601,3215031751,2152302898747,3474749660383,341550071728321,3825123056546413051]
vals=sorted(set(vals));lines=[]
for p in vals:
 ok=prime(p)
 if ok:
  a=rng.getrandbits(64);z=rng.getrandbits(64)
  lines.append(f'{p}|1|{a}|{z}|{(a+z)%p}|{(a-z)%p}|{a*z%p}|{pow(a,-1,p) if a%p else ""}')
 else:lines.append(f'{p}|0')
(Path(os.environ['QA_FIXTURES_DIR']) / 'qa15_primes.txt').write_text('\n'.join(lines)+'\n')
print(f'{len(vals)} moduli, {sum(prime(p)for p in vals)} independently validated primes')
