import re,sys
def parse(f):
    out={};lane=None
    for l in open(f):
        m=re.search(r'floatLanes=(\d+)',l)
        if m and l.strip().startswith('provider='): lane=m.group(1)+('-'+re.search(r'maxBits=(\d+)',l).group(1)); continue
        m=re.match(r'\s+(UN)?STABLE\s+(\S+) changedCases=(\d+)/\d+ hotDigest=(\w+)',l)
        if m and lane: out[(lane,m.group(2))]=(m.group(4),m.group(3))
    return out
a=parse(sys.argv[1]); b=parse(sys.argv[2])
same=diff=0
for k in sorted(a):
    if k not in b: print('missing',k); continue
    if a[k][0]==b[k][0]: same+=1
    else: diff+=1; print('HOT CHANGED',k,a[k],b[k])
print('same',same,'diff',diff,'keys',len(a),len(b))
