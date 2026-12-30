from random import Random
from fractions import Fraction
from pathlib import Path
import sys
r=Random(17030007)
def rat(x):return f'{x.numerator}/{x.denominator}'
def cmp(a,b):return (a>b)-(a<b)
def main(path):
    fs=[0,1]
    for _ in range(1200):fs.append(fs[-1]+fs[-2])
    cases=[]
    # Consecutive convergents, near ties with huge Euclidean depth;
    # all inputs fit a small fixed limb cap although cross products may not.
    for k in [17,31,63,64,127,128,255,256,511,512,1023,1024]:
      for sa,sb in [(1,1),(-1,-1),(1,-1),(-1,1)]:
        cases.append((Fraction(sa*fs[k],fs[k+1]),Fraction(sb*fs[k+1],fs[k+2])))
    for i in range(360):
      bits=r.choice([31,32,63,64,95,96,127,128,255,256,511])
      n=r.choice([-1,1])*((1<<bits)+r.choice([-1,0,1,r.randrange(100)]))
      d=(1<<r.choice([31,32,63,64,127,128,255]))+r.randrange(1,100)
      a=Fraction(n,d)
      mode=i%8
      if mode==0:b=-a
      elif mode==1:b=1/a
      elif mode==2:b=-1/a
      elif mode==3:b=Fraction(0)
      elif mode==4:b=Fraction(a.numerator+1,a.denominator)
      elif mode==5:b=Fraction(a.numerator,a.denominator+1)
      elif mode==6:b=Fraction(r.getrandbits(bits)|1,r.getrandbits(bits)|1)
      else:b=Fraction(r.randint(-10,10),r.choice([1,3,7,101]))
      cases.append((a,b))
    cases.extend([(Fraction(0),Fraction(0)),(Fraction(0),Fraction(-1)),(Fraction(-2**127,2**127-1),Fraction(1)),(Fraction(0),Fraction(1,2**256-1))])
    out=[]
    for a,b in cases:
      cap=max((abs(x).bit_length()+31)//32 for x in[a.numerator,a.denominator,b.numerator,b.denominator])
      out.append('|'.join([rat(a),rat(b),rat(a+b),rat(a-b),rat(a*b),rat(a/b)if b else '',str(cmp(a,b)),rat(1/a)if a else '',str(cap)]))
    path.write_text('\n'.join(out)+'\n');print(len(out),"exact rational arithmetic pairs, including deep Fibonacci convergents")
if __name__=="__main__":main(Path(sys.argv[1]))
