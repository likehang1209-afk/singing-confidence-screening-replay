"""Run in the supplement directory: python audit.py. Requires numpy only."""
import csv
import numpy as np
from pathlib import Path
D=Path(__file__).resolve().parent
names=['swift','crepe','pesto']
def read(filename):
    with (D/filename).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
rows=read('windows.csv')
assert len(rows)==22752
def table(rows, group='group'):
    ids=sorted({r['id'] for r in rows})
    groups=sorted({r[group] for r in rows},key=int if group=='group' and rows[0]['ann']=='0' else str)
    a=np.zeros((len(groups),3,2,4,3))
    keys=set()
    for r in rows:
        j=names.index(r['name']),['80','99'].index(r['target']),['25','50','100','150'].index(r['tol'])
        k=(r['id'],j)
        assert k not in keys
        keys.add(k)
        a[(groups.index(r[group]),)+j]+=list(map(int,[r['N'],r['pred'],r['hit']]))
    assert len(keys)==len(ids)*24
    assert (np.diff(a[...,:2],axis=-2)==0).all() and (np.diff(a[...,2],axis=-1)>=0).all()
    assert (a[...,2]<=a[...,0]).all() and (a[...,2]<=a[...,1]).all()
    return a
def scores(a):
    return 200*a[...,2]/(a[...,0]+a[...,1])
def gap(a):return np.diff(scores(a),axis=-2).squeeze(-2)
def data(alg,g=-18,ann=0):
    return [r for r in rows if r['alg']==alg and int(r['db'])==g and int(r['ann'])==ann]
np.set_printoptions(precision=6,suppress=True,linewidth=128)
def boot(x):
    n=len(x)
    ids=np.random.default_rng(20261218).integers(n,size=(5000,n))
    return gap(x[ids].sum(1))
def ci(z):return np.percentile(z,[2.5,97.5],axis=0).T
def change(z):return z[...,0]-z[...,-1]
def flip(z):return (z[...,0]>0)&(z[...,-1]<0)
for alg in ['run','dp']:
    for g in [-18,0]:
        a=table(data(alg,g))
        assert len(a)==20 and (a.sum(0)[...,0]==38857).all()
        v=a.sum(0)
        delta=gap(v)
        draws=boot(a)
        print(alg,g,'gap',delta,'intervals',ci(draws),'decline',change(delta),ci(change(draws)))
        print('pooled scores',scores(v))
        print('same-song flips',flip(gap(a)).sum(0),'macro',gap(a).mean(0),'leave out flips',flip(gap(v-a)).sum(0))
        dh=v[:,1,:,2]-v[:,0,:,2]
        cost=(v[:,1,:,1]-v[:,0,:,1])*scores(v)[:,0,:]/200
        print('P',v[:,:,0,1],'hits',v[...,2],'delta H',dh,'cost',cost)
        np.testing.assert_allclose(delta,200*(dh-cost)/(v[:,1,:,0]+v[:,1,:,1]),atol=1e-10)
        for rule in ['test','prefix']:
            z=data(alg,g)
            if rule=='test':
                z=[r for r in z if r['group'] in ['4','17']]
                assert len(z)==18*24
                print('test',gap(table(z).sum(0)))
            else:
                z=[dict(r,prefix=r['id'].split('-')[0]) for r in z]
                b=table(z,'prefix')
                print('prefix n',len(b),'decline CI',ci(change(boot(b))))
        t=draws[:,:,[0,3]]
        hat=delta[:,[0,3]]
        radius=np.percentile(abs(t-hat).max(axis=(1,2)),95)
        print('six endpoint max deviation radius',radius,'joint flip fraction',flip(draws).all(1).mean())
        for ann in [1,2]:
            a2=table(data(alg,g,ann))
            assert len(a2)==29
            print('Vocadito',ann,gap(a2.sum(0)))
# Choice regret for the two fixed candidate screens; all four windows.
def regret(v):
    return np.stack([np.maximum(0,v.max(-1)),np.maximum(0,-v.min(-1))],axis=-1)
def choice(v):
    return np.stack([np.argmin(regret(v),axis=-1),(v[...,1]>0).astype(int)],axis=-1)
for alg in ['run','dp']:
    for g in [-18,0]:
        a=table(data(alg,g))
        v=a.sum(0)
        held=choice(gap(v-a))
        print('regret',alg,g,regret(gap(v)), 'choice (robust vs 50)',choice(gap(v)),'LOO relaxed counts',held.sum(0))
        for i in range(2):
            selected=a[np.arange(len(a))[:,None],np.arange(3),held[:,:,i]]
            fixed=scores(v).max(axis=1)
            diff=fixed-scores(selected.sum(axis=0))
            print('regret vs fixed oracle by window',diff,'max',diff.max(1))
        if g==-18:
            print('fixed-cost decline component',200*(v[:,1,0,1]-v[:,0,0,1])*(scores(v)[:,0,-1]-scores(v)[:,0,0])/200/(v[:,1,0,1]+v[:,1,0,0]))
if (D/'stress.csv').exists():
    rows2=read('stress.csv')
    assert len(rows2)==157*24*6
    def key(r):return tuple(r[k] for k in 'name id target tol'.split())
    def values(r):return tuple(r[k] for k in 'pred N hit'.split())
    old={key(r):values(r) for r in data('run')}
    for m,h in [(2,8),(3,8),(4,8),(5,8),(6,8),(3,0)]:
        sub=[dict(r,ann='0') for r in rows2 if int(r['length'])==m and int(r['shift'])==h]
        if (m,h)==(3,8):
            chk={key(r):values(r) for r in sub}
            print('discrepancies',[(k,v,chk[k]) for k,v in old.items() if chk[k]!=v][:5])
            assert chk==old
        a=table(sub)
        print('duration and shift',m,h,gap(a.sum(0)), 'decline CI',ci(change(boot(a))))
        v=a.sum(0)
        print('Fig 2 inputs: extra predictions, extra matches, break-even at 150 ms; relaxed F1 at 50 ms')
        print(v[:,1,0,1]-v[:,0,0,1],v[:,1,-1,2]-v[:,0,-1,2],scores(v)[:,0,-1]*(v[:,1,0,1]-v[:,0,0,1])/200,scores(v)[:,1,1])
