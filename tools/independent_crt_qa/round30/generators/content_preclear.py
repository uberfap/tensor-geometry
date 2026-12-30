"""Proof checks for content BEFORE LCM clearing; quantify limb-cap rescues."""
from fractions import Fraction
from math import gcd,lcm
from random import Random
r=Random(17030007)
def limbs(x):return (abs(x).bit_length()+31)//32
def run():
  ncases=rescues=rawcap=0;worst=0;zero=0
  for i in range(2500):
    width=1+i%19;cap=1+(i//19)%8
    C=(1<<(32*cap-1)) if i%2==0 else r.choice([2**(16*cap)+1,17,101,7])
    common=r.choice([1,1,2**(8*cap)-1,3**min(cap*3,12)])
    fs=[Fraction(C*r.choice([-1,1,0,1,-1]),common*r.choice([1,3,5,7,17,101,257]))for _ in range(width)]
    L=lcm(*(x.denominator for x in fs));raw=gcd(*(x.numerator for x in fs))
    if raw==0:zero+=1;continue
    cleared=[x.numerator*(L//x.denominator)for x in fs];direct=gcd(*cleared)
    assert direct==raw and gcd(raw,L)==1
    primitive=[(x.numerator//raw)*(L//x.denominator)for x in fs]
    assert gcd(*primitive)==1 and all(Fraction(v*raw,L)==x for v,x in zip(primitive,fs))
    ncases+=1
    if max([limbs(x.numerator)for x in fs]+[limbs(x.denominator)for x in fs]+[limbs(L),limbs(raw)]+[limbs(v)for v in primitive])<=cap:
        rawcap+=1
        if max(map(limbs,cleared))>cap:rescues+=1;worst=max(worst,max(map(limbs,cleared))-cap)
  X=2**31
  fs=[Fraction(X,3),Fraction(X,5)]
  L=lcm(*(v.denominator for v in fs));c=gcd(*(v.numerator for v in fs));assert (L,c)==(15,X)
  prim=[(v.numerator//c)*(L//v.denominator)for v in fs];assert prim==[5,3]
  assert all(limbs(x)<=1 for x in [L,c]+prim)
  assert any(limbs(v.numerator*(L//v.denominator))>1 for v in fs)
  print("nonzero factors",ncases,"zero factors",zero,"all canonical inputs/scale/primitive fit cap",rawcap,"rescued naive overflow",rescues,"largest extra naive limbs",worst)
  print("one-limb exact case:",fs,"scale",Fraction(c,L),"primitive",prim,"naive cleared",[v.numerator*(L//v.denominator)for v in fs])
if __name__=="__main__":run()
