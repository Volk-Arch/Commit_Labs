"""§304: лептон против кварка на точном приборе (спектрально, на нулевых модах кристалла). Прибор `perstops_31` (периодический кусок D + 6, точное k = 0); поворот
C = U ⊗ X ограничен парами тонких компонент спинора: лептон — 000 ↔ 111, кварк цвета j — (бит j отличается от двух других) ↔ его дополнение. Лестница по глубине (правило
«раздельно» и «только тонкие») и отношение амплитуд лептон / кварк на каждой глубине: одинаковые ли ступени и есть ли общий множитель (§302: нужен ~3/2)."""
import os, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); os.chdir(_D)
os.environ.setdefault('DTH', '2'); os.environ.setdefault('PQ', '5/3'); os.environ.setdefault('NB', '16')
src = open('perstops_31.py', encoding='utf-8').read(); src = src[:src.index("for nb in [int(x)")]
g = {'__file__': os.path.abspath('perstops_31.py'), '__name__': 'chan'}; exec(compile(src, 'perstops_31.py', 'exec'), g)
n, wid, PW, IDX, U, Xc, off, dt, V, S2, y2, R2, TAU = (g[k] for k in ('n', 'wid', 'PW', 'IDX', 'U', 'Xc', 'off', 'dt', 'V', 'S2', 'y2', 'R2', 'TAU'))
bit = lambda s, j: (s >> (2 - j)) & 1
print('сопряжение U связывает компоненты:', sorted({(a, b) for a, b in zip(*np.nonzero(np.abs(U) > 1e-9))}))
def chan_mask(pairs):
    M = np.zeros((8, 8))
    for a, b in pairs: M[a, b] = M[b, a] = 1
    return M
lep = [(0, 7)]
quark = {j: [(s, 7 - s) for s in range(8) if bit(s, j) != bit(s, (j + 1) % 3) and bit(s, j) != bit(s, (j + 2) % 3) and s < 7 - s] for j in range(3)}
chans = {'лептон 000↔111': lep, 'кварк цвета 1': quark[0], 'кварк цвета 2': quark[1], 'кварк цвета 3': quark[2], 'весь канал': [(s, 7 - s) for s in range(4)]}
Vb = V[:, :int(os.environ['NB'].split(',')[0])]
def pert(fev, Um):
    UPm = [np.einsum('ab,lbn->lan', Um, P.conj()) for P in PW]; M = 0
    for i in range(n):
        f = fev(i)
        if not f.any(): continue
        w_ = wid[i]; P = PW[w_]; Nw = P.shape[2]; fw = f[IDX[w_]]; Dl = np.kron(P.reshape(-1, Nw).conj().T @ (UPm[w_] * fw[:, None, None]).reshape(-1, Nw), Xc)
        sl = slice(off[i] * dt, off[i + 1] * dt); M = M + Vb[sl].conj().T @ Dl @ Vb[sl].conj()
    return la.svdvals(M).max()
res = {}
for rule in ('sep', 'tn'):
    for cn, pr in chans.items():
        Um = U * chan_mask(pr); row = []
        for k in range(4):
            rk2 = R2 * TAU ** (-2 * k)
            fev = (lambda i, rk2=rk2: float(S2[i] < rk2) * (y2 < rk2).astype(float)) if rule == 'sep' else (lambda i, rk2=rk2: (y2 < min(rk2, R2 - S2[i])).astype(float))
            row.append(pert(fev, Um))
        res[(rule, cn)] = np.array(row)
        r_ = res[(rule, cn)]; st = r_[:-1] / r_[1:]
        print('%-12s %-16s амплитуда k = 0…3: %s | ступени ×%s' % ({'sep': 'раздельно', 'tn': 'только тонк.'}[rule], cn, ' '.join('%.3e' % v for v in r_), ', ×'.join('%.1f' % v for v in st)), flush=True)
    q = np.mean([res[(rule, 'кварк цвета %d' % j)] for j in (1, 2, 3)], 0)
    print('   лептон / кварк (среднее трёх цветов) по глубинам: %s' % ' '.join('%.3f' % v for v in res[(rule, 'лептон 000↔111')] / q))
print('лептон против кварка на нулях: готово')
