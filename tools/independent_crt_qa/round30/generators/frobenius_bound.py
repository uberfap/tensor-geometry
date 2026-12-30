"""Independent exact proof-oracle for Frobenius and orientation envelope bounds."""
from collections import Counter
from itertools import product
from math import isqrt, prod
from random import Random

def bound_stats(labels, dims, entries):
    counts=Counter(x for labs in labels for x in labs)
    open_labels=[k for k in sorted(dims) if counts[k]==1]
    closed_labels=[k for k in sorted(dims) if counts[k]==2]
    # Grouping by actual coordinate tuples, not row-major stride logic.
    factors=[]
    for labs, data in zip(labels,entries):
        factors.append([(dict(zip(labs,c)),v) for c,v in zip(product(*(range(dims[j]) for j in labs)),data)])
    envelope=[]
    for reverse in [False,True]:
        owners={}
        for j in closed_labels:
            ids=[i for i,labs in enumerate(labels) if j in labs]
            owners[j]=ids[int(reverse)]
        out=1
        for i, fac in enumerate(factors):
            group={}
            owned=[j for j in labels[i] if owners.get(j)==i]
            for a,v in fac:
                key=tuple(a[j] for j in owned);group[key]=max(group.get(key,0),abs(v))
            out*=sum(group.values())
        envelope.append(out)
    # Max squared norm on each fixed open slice.
    q=[]
    for i,fac in enumerate(factors):
        group={}
        opened=[j for j in labels[i] if counts[j]==1]
        for a,v in fac:
            key=tuple(a[j] for j in opened);group[key]=group.get(key,0)+v*v
        q.append(max(group.values()))
    frob=isqrt(prod(q))
    # Independent simultaneous assignment evaluation.
    dicts=[{tuple(a[j] for j in labs):v for a,v in fac}for labs,fac in zip(labels,factors)]
    def val(assignment):return prod(dic[tuple(assignment[j]for j in labs)]for labs,dic in zip(labels,dicts))
    best=0
    for o in product(*(range(dims[j])for j in open_labels)):
        os=dict(zip(open_labels,o));s=sum(val(os|dict(zip(closed_labels,c)))for c in product(*(range(dims[j]) for j in closed_labels)))
        best=max(best,abs(s))
    assert best<=min(envelope+[frob]),(labels,entries,best,envelope,frob)
    return best,min(envelope),frob

def cases():
    rng=Random(170101)
    # Supplement the former audit's existing graph fixtures with structurally
    # broader weighted graphs and concentrated coefficient distributions.
    for case in range(420):
        n=1+case%6;labels=[[]for i in range(n)];dims={}
        def edge(i,j=None):
            lab=11+17*len(dims);dims[lab]=rng.choice([1,2,2,3]);labels[i].append(lab)
            if j is not None:labels[j].append(lab)
        for i in range(n-1):
            if case%7!=4 or i%2==0:edge(i,i+1)
        if n>2 and case%5==0:edge(0,n-1)
        if n>1 and case%5==1:edge(0,1)
        for i in range(n):
            if (i+case)%3==0:edge(i)
            rng.shuffle(labels[i])
        scale=[1,2**31,2**63+1,2**125-1,2**161+101][case//6%5]
        data=[]
        for i,labs in enumerate(labels):
            size=prod(dims[j]for j in labs)
            mode=(case+i)%7
            if mode==0:v=[scale]*size
            elif mode==1:v=[rng.choice([0,0,1,-1,scale,-scale])for _ in range(size)]
            elif mode==2:v=[rng.choice([-1,1])for _ in range(size)];v[rng.randrange(size)]=scale
            elif mode==3:v=[rng.choice([0,0,0,scale,-scale])for _ in range(size)]
            elif mode==4:v=[rng.randint(-5,5)*scale for _ in range(size)]
            elif mode==5:v=[(-1)**j*(scale+j) for j in range(size)]
            else:v=[rng.randint(-20,20)for _ in range(size)]
            data.append(v)
        yield labels,dims,data

def passes(bound,fields):
    m=1
    for i,f in enumerate(fields):
        if m>2*bound:return i
        m*=f
    if m>2*bound:return len(fields)
    raise AssertionError("insufficient primes in benchmark")

if __name__=="__main__":
    # Fixed independent known primes; all field counts use exact integer products.
    fields=[2,3,5,7,11,101,103,65537,2147483647,18446744073709551557,18446744073709551533,18446744073709551521,18446744073709551437,18446744073709551427,18446744073709551359,18446744073709551337,18446744073709551293,18446744073709551263]
    # Use more known primes for the rare largest test; independently enumerate.
    from math import isqrt
    extras=[p for p in range(1000,5000) if all(p%d for d in range(2,isqrt(p)+1))]
    fields+=extras
    stats=[0]*8; examples=[]
    for labels,dims,data in cases():
        best,e,f=bound_stats(labels,dims,data);new=min(e,f);stats[0]+=1
        if f<e:stats[1]+=1
        elif e<f:stats[2]+=1
        else:stats[3]+=1
        old=passes(e,fields);better=passes(new,fields)
        stats[4]+=old;stats[5]+=better
        stats[6]+=better<old;stats[7]+=best>2**127
        if old-better>=2:examples.append((old-better,best.bit_length(),e.bit_length(),f.bit_length()))
    print("graphs/frobenius tighter/oriented tighter/tied/old passes/new passes/strict pass reductions/wide outputs:",stats)
    print("largest prime savings examples",sorted(examples,reverse=True)[:8])
    # Both orientations can be strictly worse; conversely unequal spikes
    # lead to Frobenius weaker. Two vectors with one shared label.
    for a,b in [([1,1,1],[1,1,1]),([1,1,2],[2,1,1]),([10,1,1],[1,10,1]),([10,1,1],[1,1,1])]:
        print(a,b,bound_stats([[0],[0]],{0:len(a)},[a,b]))
