"""М2, продолжение (журнал `track31-doc` §231): где живут низкие октеты одного поля с сильными остановками — вес по слоям глубины (k = 0 \\ 1, 1 \\ 2, 2 \\ точка, точка)."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(_D, 'onefield_31.py'), encoding='utf-8').read(); src = src[:src.index("prof_all = ")]
g = {'__file__': os.path.join(_D, 'onefield_31.py'), '__name__': 'of'}; exec(compile(src, 'onefield_31.py', 'exec'), g)
Bs, hb, keys, Bc, pairs, Dt, n, d, y2, r, TAU = g['Bs'], g['hb'], g['keys'], g['Bc'], g['pairs'], g['Dt'], g['n'], g['d'], g['y2'], g['r'], g['TAU']
shell = np.full(n, 3); shell[y2 >= r * r * TAU ** -6] = 2; shell[y2 >= r * r * TAU ** -4] = 1; shell[y2 >= r * r * TAU ** -2] = 0   # 0: только слой 0; 1: слой 1 без 2; 2: слой 2 без точки; 3: точка
prof_all = sum(np.clip(r * r * TAU ** (-2 * k) - y2, 0, None) for k in range(8)); prof_all /= prof_all.max()
prof1 = np.clip(r * r * TAU ** -2 - y2, 0, None) / (r * r * TAU ** -2)
for nm, f, a in (('все глубины', prof_all, 1.0), ('все глубины', prof_all, 0.3), ('только слой 1', prof1, 3.0)):
    Dfull = (sp.kron(sp.diags(a * f), sp.identity(d)) @ Dt).tocsr(); lev = []
    for k in keys:
        kp = pairs[k][0]; Dk = Bs[k].conj().T @ (Dfull @ Bc[kp]); Dk = Dk.toarray() if sp.issparse(Dk) else np.asarray(Dk)
        M = np.block([[hb[k], Dk], [Dk.conj().T, -hb[kp].conj()]]); e, V = la.eigh((M + M.conj().T) / 2)
        m1 = hb[k].shape[0]
        for q in np.where(np.abs(e) < 0.3)[0]:
            vp = Bs[k] @ V[:m1, q]; vh = Bc[kp] @ V[m1:, q]; w = (np.abs(vp.reshape(n, d)) ** 2).sum(1) + (np.abs(vh.reshape(n, d)) ** 2).sum(1)
            lev.append((abs(e[q]), np.array([w[shell == s].sum() for s in range(4)]) / w.sum()))
    lev.sort(key=lambda t: t[0]); seen = []
    for E, wv in lev:
        if not seen or abs(E - seen[-1][0]) > 1e-3: seen.append((E, wv, 1))
        else: seen[-1] = (seen[-1][0], seen[-1][1], seen[-1][2] + 1)
    print('%s, a = %g:' % (nm, a))
    for E, wv, c_ in seen: print('   |E| = %.4f (×%d): вес по слоям 0 | 1 | 2 | точка = %s' % (E, c_, ' | '.join('%.3e' % x for x in wv)))
print('октеты: готово')
