import glob, json, os, statistics, sys
raw=sys.argv[1]; pairs=[p.split(':') for p in sys.argv[2:]]
forks={}
for path in sorted(glob.glob(raw+'/*.json')):
    arm=os.path.basename(path).split('-')[0]
    for row in json.load(open(path)):
        b=row['benchmark'].rsplit('.',1)[-1].replace('simd','').replace('matVecDot_fused','matVec')
        key=f"{b} {row['params']['dim']}"
        forks.setdefault(key,{'_hi':row['mode']=='thrpt'}).setdefault(arm,[]).extend(statistics.fmean(f) for f in row['primaryMetric']['rawData'])
print(f"{'cell':22}"+''.join(f"{b+'/'+a:>20}" for a,b in pairs))
order=lambda k:(k.split()[0], int(k.split()[1]))
for k in sorted(forks,key=order):
    d=forks[k]; hi=d['_hi']; line=f"{k:22}"
    for a,b in pairs:
        A,B=d[a],d[b]; r=statistics.median(B)/statistics.median(A)
        p=sum((x>y) if hi else (x<y) for x in B for y in A)/(len(A)*len(B))
        dis=max(A)<min(B) or max(B)<min(A); f='*' if (dis or p<=0.10 or p>=0.90) else ' '
        line+=f"{r:>9.3f} P{p:4.2f}{f:1}    "
    print(line)
