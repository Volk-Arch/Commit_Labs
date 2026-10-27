"""К7л: радиус окрестности ямок (вопрос пользователя; журнал `track31-doc` §158). Множество S_k = ямки (W = 8.35 и 9.13, 256 меток — вершины и грани золотого куба, §157) + k слоёв
соседей по графу оператора. S_k замкнуто относительно симметрий окна (повороты на 90°, перестановки плоскостей) — проверяется: каждая орбита меток целиком внутри или вне. Тогда оператор,
обрезанный на S_k, режется на те же 64 сектора (быстро). Нуль-точки массы стенки — вещественные собственные числа Γ₇(H₀ − ε·V)|S_k по секторам (приём пучка); сравнение с полным окном:
одно поколение (≈ 4.69 при ε = 0.01, ×8) и тройка с «двойкой» (11.67/11.68 ×16, 11.72 ×24)."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
exec(open(os.path.join(_D, 'sec6_31.py'), encoding='utf-8').read().split('# нуль тройки')[0])
Y = c[I]; n = len(I); Hc = H0.tocsr(); g7 = G7[:d, :d].toarray()
Wl = np.array([np.real(np.trace(g7 @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)]); Wr = np.round(Wl, 2)
rr, cc = Hc.nonzero(); lr, lc = rr // d, cc // d; m_ = lr != lc
adj = sp.csr_matrix((np.ones(m_.sum()), (lr[m_], lc[m_])), shape=(n, n)).tocsr()
pk = np.where((np.abs(Wl - 8.348) < 0.01) | (np.abs(Wl - 9.133) < 0.01))[0]
# опора на сектора: столбцы базиса сектора — по орбитам; столбец берём, если его носитель целиком в S
sup = {kk: [np.unique(B[:, j].nonzero()[0] // d) for j in range(B.shape[1])] for kk, B in Bs.items()}
VP = Vp if 'Vp' in dir() else None
def run(S, nm):
    inS = np.zeros(n, bool); inS[S] = True; closed = True; cr = []
    Pm = sp.diags(np.repeat(inS.astype(float), d))
    HS = (Pm @ (H0 - eb * Vp) @ Pm).tocsr() if VP is not None else (Pm @ H0 @ Pm).tocsr()
    for kk, B in Bs.items():
        cols = [j for j, s_ in enumerate(sup[kk]) if inS[s_].all()]
        part = [j for j, s_ in enumerate(sup[kk]) if inS[s_].any() and not inS[s_].all()]
        if part: closed = False
        if not cols: continue
        Bk = B[:, cols]; h = (Bk.conj().T @ (HS @ Bk)).toarray(); gg = (Bk.conj().T @ (G7 @ Bk)).toarray()
        ev = la.eigvals(gg @ h); re_ = ev[np.abs(ev.imag) < 1e-6 * np.maximum(1, np.abs(ev.real))].real
        cr += list(re_[(re_ > 3) & (re_ < 13.5)])
    cr = np.sort(cr); vals, cnts = np.unique(np.round(cr, 2), return_counts=True)
    low = '  '.join('%.2f×%d' % (v, k) for v, k in zip(vals, cnts) if v < 6.5); hi = '  '.join('%.2f×%d' % (v, k) for v, k in zip(vals, cnts) if 10.5 < v < 13.0)
    print('%-26s меток %4d, замкнуто по симметрии: %s | нуль-точки 3…6.5: %s | 10.5…13: %s   %.0f с' % (nm, len(S), 'да' if closed else 'НЕТ', low[:300] or '—', hi[:500] or '—', time.time() - T0), flush=True)
S = pk.copy(); run(S, 'ямки (k = 0)')
for k in range(1, int(os.environ.get('KMAX', '6')) + 1):
    S = np.unique(np.concatenate([S, adj[S].nonzero()[1]])); run(S, 'ямки + %d слой(я/ёв)' % k)
    if len(S) == n: break
run(np.arange(n), 'всё окно (эталон)')
print('К7л-итог. готово')
