import os
from random import Random
from itertools import product
from math import prod
from collections import Counter
from pathlib import Path
rng=Random(153547)
def tensor_value(x,labels,dims,assignment):
 pos=0
 for lab in labels:pos=pos*dims[lab]+assignment[lab]
 return x[pos]
def solve(dims,labels,tensors):
 counts=Counter(x for labs in labels for x in labs)
 open_labs=sorted(x for x in dims if counts[x]==1)
 closed_labs=sorted(x for x in dims if counts[x]==2)
 shape=[dims[x]for x in open_labs]
 values=[]
 for o in product(*(range(dims[z])for z in open_labs)):
  os=dict(zip(open_labs,o));q=0
  for c in product(*(range(dims[z])for z in closed_labs)):
   a=os|dict(zip(closed_labs,c));q+=prod(tensor_value(x,labs,dims,a)for x,labs in zip(tensors,labels))
  values.append(q)
 return open_labs,shape,values
def oriented_envelope(dims,labels,tensors,reverse=False):
 owner={}
 for index in dims:
  incident=[i for i,labs in enumerate(labels) if index in labs]
  if len(incident)==2: owner[index]=incident[1 if reverse else 0]
 result=1
 for i,labs in enumerate(labels):
  maxima={}
  own=[z for z in labs if owner.get(z)==i]
  for coord in product(*(range(dims[z]) for z in labs)):
   assign=dict(zip(labs,coord))
   group=tuple(assign[z] for z in own)
   value=abs(tensor_value(tensors[i],labs,dims,assign))
   maxima[group]=max(maxima.get(group,0),value)
  result*=sum(maxima.values())
 return result
def enc(x):return ','.join(map(str,x))
def encrow(x):return ';'.join(map(enc,x))
lines=[];wide=zero=0;products=0
for case in range(120):
 n=1+case%5;d={};labels=[[]for _ in range(n)]
 def edge(a,b=None):
  i=13+len(d)*13+rng.randrange(0,7);assert i not in d;d[i]=rng.choice([1,2,2,3]);labels[a].append(i)
  if b is not None:labels[b].append(i)
 mode=case//5%8
 if mode in (0,1,2,3):
  for i in range(n-1):edge(i,i+1)
  if mode==1 and n>2:edge(n-1,0)
  if mode==2 and n>1:edge(0,1) # multiedge
  if mode==3 and n>2:edge(0,2)
 elif mode==4:
  for i in range(n-1):
   if i%2:edge(i,i+1)
 elif mode==5:pass # disconnected outer products
 elif mode==6 and n>=2:edge(0,n-1)
 elif mode==7:pass # all scalars
 if mode!=7:
  for i in range(n):
   if (i+case)%3!=0:edge(i)
   if (i+case)%7==0:edge(i)
 for labs in labels:rng.shuffle(labs)
 scale=[1,2**31,2**63,2**87+13,2**127-1][case//10%5]
 data=[[rng.choice([0,0,-1,1,-2,2,scale,-scale,scale+1,-scale-1]) for _ in range(prod(d[j]for j in labs))]for labs in labels]
 if case%11==0:data[case%n]=[0]*len(data[case%n])
 if case%17==0:
  data=[[scale+1 for v in x]for x in data]
 out_labs,shape,values=solve(d,labels,data);counts=Counter(x for labs in labels for x in labs)
 bound=prod(sum(map(abs,x))for x in data);assert all(abs(v)<=bound for v in values)
 wide+=sum(v.bit_length()>127 for v in values);zero+=bound==0
 products+=len(values)*prod(d[j]for j in d if counts[j]==2)
 pairs=[];acc=0
 for i in range(1,n):pairs.append([i,acc] if i%2 else [acc,i]);acc=n+i-1
 di=list(d.items());rng.shuffle(di)
 lines.append('|'.join([enc(k for k,v in di),enc(v for k,v in di),encrow(labels),encrow([[d[j]for j in labs]for labs in labels]),encrow(data),enc(out_labs),enc(shape),enc(values),str(bound),encrow(pairs),str(min(oriented_envelope(d,labels,data),oriented_envelope(d,labels,data,True)))]))
(Path(os.environ['QA_FIXTURES_DIR']) / 'qa15_network.txt').write_text('\n'.join(lines)+'\n')
print(f'{len(lines)} arbitrary signed graph cases; {sum(len(s.split("|")[7].split(",")) for s in lines)} exact outputs ({wide} >i128, {zero} zero-bound), {products} direct simultaneous index assignments')
