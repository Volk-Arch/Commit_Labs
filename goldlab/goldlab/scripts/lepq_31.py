"""§300: лептон против кварка одного цвета — жёсткость канала бидублета на одну пару состояний, без пары ν^cν^c и с ней (поиск множителя ~1.7 у лептонов, §299)."""
import os, itertools, numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__))); os.environ.setdefault('NP', '400')
src=open('bitsea_31.py',encoding='utf-8').read(); head=src[:src.index("R = float(os.environ.get('R'")]
g={'__file__':os.path.abspath('bitsea_31.py'),'__name__':'x'}; exec(head,g)
E,sample,C,b=g['E'],g['sample'],g['C'],g['b']
# индекс состояния = биты (бит j ↔ разряд 4−j в JW: |n1..n5⟩, n1 — старший)
bits=lambda i: [(i>>(4-j))&1 for j in range(5)]
lep=[i for i in range(32) if len(set(bits(i)[:3]))==1]
def color(i):
    c=bits(i)[:3]
    if len(set(c))==1: return None
    odd=[j for j in range(3) if c.count(c[j])==1]; return odd[0]
q1=[i for i in range(32) if color(i)==0]
P=sample(1.0,1.0); F=0.05; v=np.zeros(32); v[0]=1; MR=np.outer(v,v)
for nm,M0 in (('низ C·b₅',C@b[4]),('верх C·b₅†',C@b[4].T)):
    for R in (0.0,1e3):
        ER=E(P,R*MR); out=[]
        for sn,S in (('лептоны',lep),('кварки, цвет 1',q1)):
            Pm=np.zeros((32,32)); Pm[np.ix_(S,S)]=1; M=M0*Pm; n2=(np.abs(M)**2).sum()
            a=(E(P,R*MR+F*M)-ER)/F**2/n2; out.append((sn,a,n2))
        print('%s, пара R=%g: '%(nm,R)+'; '.join('%s: жёсткость на пару %.5f (пар %.0f)'%o for o in out)+';  лептон/кварк = %.3f'%(out[0][1]/out[1][1]),flush=True)
