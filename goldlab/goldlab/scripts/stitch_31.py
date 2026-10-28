"""Сшивка (журнал `track31-doc` §253): сколько конденсата доходит от «больших» событий до событий с малым тонким миром по толстым нитям — без допущения «источник на ободе» (§252).
Цепочка 1 + 6 (как `stops_31`, семейства событий). Конденсат (Намбу, канал U, профиль по меткам f, амплитуда a) включён только на событиях с большим миром (≥ WMIN меток).
Наведённая пара на событии j — аномальная функция F_j = Σ_{E_n > 0} u_n(j) v_n(j)ᴴ (8 × 8 в базисе семейства события); её норма по мирам против событий 5917 (сам конденсат там есть).
Профили f: ровный и режим на пороге (§242). Выход — «освещённость» миров 245 (второе поколение), 13 (первое), точки."""
import os, sys, time, itertools, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
os.environ['NLEV'] = '1'; os.environ.setdefault('XMAX', '300')
src = open(os.path.join(_D, 'transport_31.py'), encoding='utf-8').read(); src = src[:src.index("e, V = la.eigh(H, subset_by_value")]
g = {'__file__': os.path.join(_D, 'transport_31.py'), '__name__': 'tr'}; exec(compile(src, 'transport_31.py', 'exec'), g)
H, WS, wid, L, off, NW, R0, TAU, y2, G, d, cp, I, c, n, sh = (g[k] for k in ('H', 'WS', 'wid', 'L', 'off', 'NW', 'R0', 'TAU', 'y2', 'G', 'd', 'cp', 'I', 'c', 'n', 'sh'))
def Umat(eps):
    for r in range(7):
        for S in itertools.combinations(range(6), r):
            M = np.eye(d, dtype=complex)
            for i in S: M = M @ G[i]
            if all(np.allclose(M @ a_.conj() @ M.conj().T, eps * a_) for a_ in G): return M
U = Umat(1); N = H.shape[0]; A_ = float(os.environ.get('A', '0.05'))
W_ = os.path.join(_D, '..', '..', 'work'); bs = np.load(os.path.join(W_, 'bitshelf.npz')); TY = [tuple(int(x) for x in t) for t in bs['types']]
av = np.abs(c[I]); lev = [0.0, 1 / TAU, 1.0, TAU]; tix = np.array([TY.index(tuple(int((np.abs(av[l] - v) < 1e-9).sum()) for v in lev)) for l in range(n)])
g2 = np.load(os.path.join(W_, 'gap2.npz')); chi, cnt = g2['chi'], g2['cnt']; T = len(cnt)
Gd = np.concatenate([np.ones(T), -5 / 27 * np.ones(T)]); n2 = np.concatenate([cnt, cnt]); ev_, EV_ = la.eig(np.diag(Gd / n2) @ chi); a10 = EV_[:T, np.argmax(ev_.real)].real
f_mode = a10[tix]; f_mode = f_mode / np.sqrt((f_mode ** 2).mean())
msz = np.array([int((y2 <= sh[w] + 1e-9).sum()) for w in range(NW)])
def Dw(f):
    out = []
    for w in range(NW):
        P = WS[w][1]; X = np.einsum('ab,lbn->lan', U, P.conj()) * f[:, None, None]; out.append(P.reshape(-1, P.shape[2]).conj().T @ X.reshape(-1, P.shape[2]))
    return out
for WMIN in [int(x) for x in os.environ.get('WMINS', '2297,5917').split(',')]:
    for nm, f in (('ровный', np.ones(n)), ('режим на пороге', f_mode)):
        Dl = Dw(f); D = np.zeros((N, N), complex); on = msz[wid] >= WMIN
        for i in range(L):
            if on[i]: D[off[i]:off[i + 1], off[i]:off[i + 1]] = A_ * Dl[wid[i]]
        Hb = np.block([[H, D], [D.conj().T, -H.conj()]]); e, V = la.eigh((Hb + Hb.conj().T) / 2); pos = e > 0
        u, v = V[:N, pos], V[N:, pos]
        Fn = np.array([la.norm(u[off[i]:off[i + 1]] @ v[off[i]:off[i + 1]].conj().T) for i in range(L)])
        ref = Fn[msz[wid] == 5917].mean()
        print('конденсат на событиях с миром ≥ %d меток (%d из %d), профиль %s: наведённая пара |F| по мирам (к событиям 5917): %s   %.0f с' % (WMIN, on.sum(), L, nm,
              ', '.join('%d: %.3e' % (msz[w], Fn[wid == w].mean() / ref) for w in range(NW) if (wid == w).any()), time.time() - T0), flush=True)
        r = {m_: Fn[msz[wid] == m_].mean() / ref for m_ in (245, 13, 1)}
        print('   поколения (5917 : 245 : 13 : точка) = 1 : %.2e : %.2e : %.2e' % (r[245], r[13], r[1]), flush=True)
print('сшивка: готово   %.0f с' % (time.time() - T0))
