"""Global componentwise orientation improvement and exact small orientation search."""
from itertools import product
from math import prod
from collections import Counter
from frobenius_bound import cases, bound_stats
def audit(labels,dims,data):
    counts=Counter(x for labs in labels for x in labs)
    edges={j:tuple(i for i,labs in enumerate(labels) if j in labs) for j in dims if counts[j]==2}
    incident=[[j for j in labs if counts[j]==2]for labs in labels]
    # Precompute the small potential on all ownership subsets.
    fac=[]
    for labs,inc,values in zip(labels,incident,data):
        coords=list(product(*(range(dims[j])for j in labs)))
        f={}
        for mask in range(1<<len(inc)):
            owned=[labs.index(j)for k,j in enumerate(inc)if mask>>k&1]
            group={}
            for c,v in zip(coords,values):
                key=tuple(c[k]for k in owned);group[key]=max(group.get(key,0),abs(v))
            f[mask]=sum(group.values())
        fac.append(f)
    keys=sorted(edges)
    def factors(bits):
        owners={j:edges[j][bits[k]]for k,j in enumerate(keys)}
        return [fac[i][sum(1<<k for k,j in enumerate(inc) if owners[j]==i)]for i,inc in enumerate(incident)]
    lo=factors((0,)*len(keys));hi=factors((1,)*len(keys))
    old=min(prod(lo),prod(hi))
    # Connected components can choose low/high orientation independently.
    cc=[{i}for i in range(len(labels))]
    for a,b in edges.values():
        u=next(c for c in cc if a in c);v=next(c for c in cc if b in c)
        if u is not v:u.update(v);cc.remove(v)
    component=prod(min(prod(lo[i]for i in c),prod(hi[i]for i in c))for c in cc)
    # Exact small all-orientation reference. Directed cycles are permitted:
    # independent label ownership matters, not orientation acyclicity.
    optimal=min(prod(factors(bits))for bits in product([0,1],repeat=len(keys)))
    # Greedy coordinate descent from each uniform orientation, deterministic.
    def greedy(bits):
        bits=list(bits);score=prod(factors(bits))
        while True:
            changed=False
            for i in range(len(bits)):
                bits[i]^=1;new=prod(factors(bits))
                if new<score:score=new;changed=True
                else:bits[i]^=1
            if not changed:return score
    g=min(greedy((0,)*len(keys)),greedy((1,)*len(keys)))
    best,_,_=bound_stats(labels,dims,data)
    assert best<=optimal<=min(component,g)<=old
    return old,component,g,optimal,best

if __name__=="__main__":
    stats=[0]*7
    for labs,dims,data in cases():
        old,comp,g,opt,actual=audit(labs,dims,data)
        stats[0]+=1;stats[1]+=comp<old;stats[2]+=g<old;stats[3]+=opt<old;stats[4]+=g==opt;stats[5]+=min(comp,g)==opt;stats[6]+=opt==actual
    print("graphs/componentwise improves/greedy improves/global improves/greedy exact=min/combined exact/optimal bound attained:",stats)
    # 64 disconnected contractions, each dot product is exactly sum(A).
    # Opposite placement of skew factor in alternating pair defeats global lo/hi.
    n=1024;X=2**63-1;a=[X]+[1]*(n-1);b=[1]*n
    s=sum(a);bad=X*n;m=64
    old=(s*bad)**(m//2);new=s**m
    # Compare abstract fixed prefix of near-u64 primes (actual primes).
    from frobenius_bound import passes
    from math import isqrt
    fields=[p for p in range(1000,30000)if all(p%d for d in range(2,isqrt(p)+1))]
    old_small=passes(old,fields);new_small=passes(new,fields)
    print("64 disjoint dots, factor count=128, extent",n,"old/new bit lengths",old.bit_length(),new.bit_length(),"small-prime passes",old_small,new_small,"bit reduction",old.bit_length()-new.bit_length())
    # Choose scaling to illustrate exact common near-u64 prime field budget.
    # Counts in 64-bit-like fields approximate only; actual selected prime products in real pipeline.
