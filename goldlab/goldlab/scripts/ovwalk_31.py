"""Д1.2 прототип (журнал `track31-doc` §183): блуждание по нитям на тонком кубе — без Вильсона и без M.
Срез — метки самодуального куба (5917). Нить вдоль оси a: цепочка меток с одинаковыми прочими координатами, шаг — к следующей существующей метке (как осевые преемники порядка, Д1.1).
Спинор 8 (Γ_a тонкие). Шаг по оси a: T_a — компонента P_a⁺ = (1 + Γ_a)/2 уходит на соседа по +a, P_a⁻ — по −a; у грани (соседа нет) — отражение R_a = Γ₇Γ_a (переводит P⁺ ↔ P⁻, унитарно) — нить
поворачивает назад (тонкое пространство ограничено). Блуждание U = C·T₅…T₀ (C = exp(−i m Γ₇ ...) — монета массы; m = 0 — безмассово). Спектр: e^{−iω}; лёгкие — ω ≈ 0; двойники с нечётной рябью — ω ≈ π.
Печать: сколько состояний при ω = 0 и ω = π точно и вблизи, где они живут (вершины / рёбра / прочее), Γ₇ (киральность), разные порядки шагов по осям."""
import os, sys, math, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from worldgen31 import gammas
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24)
_, c, cp, I, w = thin_set_r(float(os.environ.get('RTHIN', R0))); Y = c[I]; n = len(I)
G6, _ = gammas(6); G6 = [np.array(g, complex) for g in G6]; d = G6[0].shape[0]
g7 = np.eye(d, dtype=complex)
for g in G6: g7 = g7 @ g
g7 = g7 * (1j ** 3); g7 = g7 / np.sqrt(np.abs((g7 @ g7)[0, 0]))
key = {tuple(v): i for i, v in enumerate(I)}
def step(a):
    """T_a: унитарный шаг по оси a с отражением у граней."""
    Pp = (np.eye(d) + G6[a]) / 2; Pm = (np.eye(d) - G6[a]) / 2; Ra = (G6[(a + 1) % 6] if os.environ.get('REFL') == 'b' else g7 @ G6[a])   # REFL=b: отражение Γ_{a+1} (R² = +1) вместо Γ₇Γ_a (R² = −1)
    nxt = np.full(n, -1); prv = np.full(n, -1)
    for i, v in enumerate(I):
        u = list(v)
        for s in range(1, len(c)):                                                   # следующая существующая метка по +a
            if v[a] + s >= len(c): break
            u[a] = v[a] + s; j = key.get(tuple(u))
            if j is not None: nxt[i] = j; break
        u = list(v)
        for s in range(1, len(c)):
            if v[a] - s < 0: break
            u[a] = v[a] - s; j = key.get(tuple(u))
            if j is not None: prv[i] = j; break
    blocks_r, blocks_c, blocks_v = [], [], []
    bi, bj = np.meshgrid(np.arange(d), np.arange(d), indexing='ij'); bi = bi.ravel(); bj = bj.ravel()
    def put(dst, srcs, M):
        blocks_r.append((dst[:, None] * d + bi[None, :]).ravel()); blocks_c.append((srcs[:, None] * d + bj[None, :]).ravel()); blocks_v.append(np.tile(M.ravel(), len(dst)))
    i_all = np.arange(n)
    m_ = nxt >= 0; put(nxt[m_], i_all[m_], Pp); put(i_all[~m_], i_all[~m_], Ra @ Pp)
    m_ = prv >= 0; put(prv[m_], i_all[m_], Pm); put(i_all[~m_], i_all[~m_], Ra @ Pm)
    T = sp.csr_matrix((np.concatenate(blocks_v), (np.concatenate(blocks_r), np.concatenate(blocks_c))), shape=(n * d, n * d))
    return T, (nxt < 0).sum(), (prv < 0).sum()
Ts = []
for a in range(6):
    T, e1, e2 = step(a); x = np.random.default_rng(a).normal(size=n * d) + 1j * np.random.default_rng(a + 9).normal(size=n * d)
    Ts.append(T); print('ось %d: концов нитей +%d / −%d; унитарность |T x| / |x| − 1 = %.1e   %.0f с' % (a, e1, e2, np.linalg.norm(T @ x) / np.linalg.norm(x) - 1, time.time() - T0), flush=True)
G7 = sp.kron(sp.identity(n), sp.csr_matrix(g7)).tocsr()
ab = np.abs(Y); vert = (np.abs(ab - TAU) < 1e-6).all(1); edge5 = ((np.abs(ab - TAU) < 1e-6).sum(1) == 5)
def where(v):
    p = (np.abs(v.reshape(n, d)) ** 2).sum(1); return p[vert].sum(), p[edge5].sum()
for order in [s for s in os.environ.get('ORDERS', '012345,024135').split(',')]:
    for m in [float(x) for x in os.environ.get('MS', '0').split(',')]:
        Cm = sp.kron(sp.identity(n), sp.csr_matrix(la.expm(-1j * m * g7))).tocsr() if m else None
        seq = [Ts[int(ch)] for ch in order]; seqH = [T.conj().T.tocsr() for T in seq][::-1]
        def Uf(x):
            for T in seq: x = T @ x
            return Cm @ x if Cm is not None else x
        def UHf(x):
            if Cm is not None: x = Cm.conj().T @ x
            for T in seqH: x = T @ x
            return x
        K = sla.LinearOperator((n * d, n * d), matvec=lambda x: 0.5 * (Uf(x) + UHf(x)), dtype=complex)        # cos ω, без умножения матриц (заполнение)
        out = []
        NB = int(os.environ.get('NB', '96')); NIT = int(os.environ.get('NIT', '6')); DEG = int(os.environ.get('DEG', '60'))
        def Kblk(X): return np.column_stack([K.matvec(X[:, q]) for q in range(X.shape[1])])
        for target, nm in ((1.0, 'ω≈0'), (-1.0, 'ω≈π')):
            sgn = target                                                                          # ищем верх спектра sgn·K (cos ω → ±1)
            rng = np.random.default_rng(7); X = rng.normal(size=(n * d, NB)) + 1j * rng.normal(size=(n * d, NB)); X, _ = np.linalg.qr(X)
            cut = float(os.environ.get('CUT', '0.97'))                                             # подавляем [−1, cut], усиливаем (cut, 1]
            e_c = (1 + cut) / 2; e_h = (1 - cut) / 2
            for it in range(NIT):
                # фильтр Чебышёва степени DEG на отрезке [−1, cut] для оператора sgn·K
                Y0 = X; Y1 = (sgn * Kblk(X) - (cut - 1) / 2 * X) / ((cut + 1) / 2)
                for q in range(2, DEG + 1):
                    Y2 = 2 * (sgn * Kblk(Y1) - (cut - 1) / 2 * Y1) / ((cut + 1) / 2) - Y0; Y0, Y1 = Y1, Y2
                X, _ = np.linalg.qr(Y1)
                Hs = X.conj().T @ (sgn * Kblk(X)); Hs = (Hs + Hs.conj().T) / 2; th, W = la.eigh(Hs); X = X @ W[:, ::-1]; th = th[::-1]
                print('      %s итерация %d: верх sgn·K: %s   %.0f с' % (nm, it, ' '.join('%.6f' % x for x in th[:8]), time.time() - T0), flush=True)
            om = np.arccos(np.clip(sgn * th, -1, 1)); om = np.abs(om - (0 if target > 0 else np.pi))
            exact = int((om < 1e-5).sum())
            loc = [where(X[:, q]) for q in range(min(max(exact, 6), NB))]
            c7 = [float(np.real(X[:, q].conj() @ (G7 @ X[:, q]))) for q in range(min(max(exact, 6), NB))]
            out.append('%s: точно (|Δω| < 1e-5) %d; |Δω| первых 24: %s; вершины/рёбра у первых: %s; Γ₇: %s' % (nm, exact, ' '.join('%.4f' % x for x in om[:24]),
                       ' '.join('%.2f/%.2f' % l for l in loc[:6]), ' '.join('%+.2f' % x for x in c7[:6])))
        print('порядок %s, m = %g:\n   %s\n   %s   %.0f с' % (order, m, out[0], out[1], time.time() - T0), flush=True)
print('блуждание: готово   %.0f с' % (time.time() - T0))
