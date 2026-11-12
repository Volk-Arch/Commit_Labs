"""Движок мира, опыт 3б (Е3б): готовые атомы подстраиваются — H₂ как полное взаимодействие конфигураций в пространстве, натянутом на ГОТОВЫЕ состояния двух атомов (журнал `track31-doc` §62).
§52: Гайтлер — Лондон из двух недеформированных атомов берёт 66 % связи. Здесь атомы могут деформироваться, но только из готового материала: каждый атом — предмет
«водород, нижние уровни» (1s, 2s, 2p×3, решётка 80³, a₀ = 4ā); молекула ищет лучшее двухэлектронное состояние (синглет) в пространстве произведений этих функций на двух центрах
(сжатие и поляризация атома = примесь 2s и 2p). Все интегралы — на той же решётке теми же правилами (кинетика, поле G, отталкивание электронов свёрткой), ядра — через κ/R (§52).
Уровни базиса: [1s] на каждом центре (Гайтлер — Лондон + ионные — Вейнбаум); [1s, 2s, 2p] на каждом; + орбитали σ_g, σ_u точного H₂⁺ той же решётки (собранные заново, не из готовых).
Эталоны: §52 (Гайтлер — Лондон 3.13 эВ); полный 6D-счёт на решётке `twoe31` (0.1730 Ha); точное H₂ 0.1745 Ha = 4.75 эВ при 1.401 a₀."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import engine31 as E
from scipy.sparse.linalg import eigsh, LinearOperator
HA_EV = 27.211386

def ready_states(N=80, m=1.0, kap=0.25):
    U, obj = E.load('Hlev', N, m, kap)
    if U is None: U, obj = E.build_states(N, m, kap, k=5)
    W = E.World(N, m, kap); Ev = np.array(obj['E'])
    par = [float((U[..., i] * np.flip(np.roll(U[..., i], -1, axis=(0, 1, 2)), axis=(0, 1, 2))).sum()) for i in range(U.shape[-1])]
    n2 = [i for i in range(1, U.shape[-1]) if abs(Ev[i] - (-0.125 * m * kap ** 2)) < 0.15 * 0.125 * m * kap ** 2]
    P2 = [U[..., i] for i in n2 if par[i] < 0]; cand = [np.transpose(v, pm) for v in P2 for pm in ((0, 1, 2), (1, 2, 0), (2, 0, 1), (1, 0, 2), (0, 2, 1), (2, 1, 0))]
    Bm = np.array([c.ravel() for c in cand]).T; Uq, Sq, _ = np.linalg.svd(Bm, full_matrices=False); P2 = [Uq[:, k].reshape(W.sh) for k in range(3)]
    S2 = [U[..., i] for i in n2 if par[i] > 0][:1]
    return W, obj, U[..., 0], S2, P2

if __name__ == '__main__':
    T0 = time.time(); N = 80; m = 1.0; kap = 0.25; a0 = 4.0; Ha = m * kap ** 2
    W, obj, s1, S2, P2 = ready_states(N, m, kap); E1 = obj['E'][0]
    print('предмет «%s» взят готовым (собран %s): 1s, 2s ×%d, 2p ×%d; E₁s = %.5f Ha   %.0f с' % (obj['kind'], obj['made'], len(S2), len(P2), E1 / Ha, time.time() - T0), flush=True)
    Gq = np.fft.fftn(W.G).real; conv = lambda r: np.fft.ifftn(np.fft.fftn(r) * Gq).real
    Rs = [int(x) for x in os.environ.get('RS', '5,6,7,8,10').split(',')]; res = {}
    for R in Rs:
        VA = W.V_nucleus(); VB = W.V_nucleus((R, 0, 0)); V = VA + VB; Hf = W.H(V)
        atomA = [s1] + S2 + P2; atomB = [np.roll(f, R, axis=0) for f in atomA]
        # точное H₂⁺ той же решётки (σ_g, σ_u) — уровень «собрано заново»
        w, Vg = eigsh(LinearOperator((N ** 3,) * 2, matvec=lambda v: Hf(v).real, dtype=float), k=2, which='SA', tol=1e-8, v0=(s1 + atomB[0]).ravel())
        sig = [Vg[:, i].reshape(W.sh) for i in np.argsort(w)]
        levels = {'[1s] (ГЛ + ионные)': [s1, atomB[0]], '[1s, 2s, 2p] готовые': atomA + atomB, '[1s, 2s, 2p] + σ_g, σ_u H₂⁺': atomA + atomB + sig}
        out = {}
        for nm, basis in levels.items():
            X = np.array([b.ravel() for b in basis]); S = X @ X.T
            ev, Ue = np.linalg.eigh(S); keep = ev > 1e-6 * ev.max(); C = Ue[:, keep] / np.sqrt(ev[keep])          # Лёвдин/канонизация
            phi = (C.T @ X); n = phi.shape[0]
            Hphi = np.array([Hf(p).real for p in phi]); h = phi @ Hphi.T; h = (h + h.T) / 2
            P = phi.reshape((n,) + W.sh); pairs = [(i, j) for i in range(n) for j in range(i, n)]
            pot = {}; eri = np.zeros((n, n, n, n))
            for (i, j) in pairs: pot[(i, j)] = conv(P[i] * P[j])
            for (i, j) in pairs:
                for (k, l) in pairs:
                    v = kap * float((pot[(i, j)] * P[k] * P[l]).sum())
                    for a_, b_ in ((i, j), (j, i)):
                        for c_, d_ in ((k, l), (l, k)): eri[a_, b_, c_, d_] = v
            # 2 электрона, синглет: пространственная функция симметрична; базис χ_i(1)χ_j(2), H = h⊗1 + 1⊗h + (ik|jl)
            I_ = np.eye(n); Hci = np.einsum('ik,jl->ijkl', h, I_) + np.einsum('ik,jl->ijkl', I_, h) + np.einsum('ikjl->ijkl', eri)
            Hci = Hci.reshape(n * n, n * n); Ps = (np.eye(n * n) + np.einsum('ik,jl->ijlk', I_, I_).reshape(n * n, n * n)) / 2
            wv, vv = np.linalg.eigh(Hci); sym = np.array([np.linalg.norm(Ps @ vv[:, k]) for k in range(len(wv))]) > 0.99
            e2 = wv[sym][0]; Ebind = (e2 + kap / R - 2 * E1) / Ha; out[nm] = Ebind
        res[R] = out
        print('R = %2dā = %.2f a₀: энергия связи (Ha) — %s   %.0f с' % (R, R / a0, '; '.join('%s %+.5f' % (k, v) for k, v in out.items()), time.time() - T0), flush=True)
    def minimum(vals):
        Rr = sorted(vals); y = [vals[r] for r in Rr]; i = int(np.argmin(y))
        if 0 < i < len(Rr) - 1 and Rr[i + 1] - Rr[i] == Rr[i] - Rr[i - 1]:
            hh = Rr[i] - Rr[i - 1]; y0, y1, y2 = y[i - 1], y[i], y[i + 1]; den = y0 - 2 * y1 + y2
            return Rr[i] + 0.5 * hh * (y0 - y2) / den, y1 - (y0 - y2) ** 2 / (8 * den)
        return Rr[i], y[i]
    for nm in res[Rs[0]]:
        Rm, Em = minimum({R: res[R][nm] for R in Rs})
        print('%s: минимум R_e ≈ %.2f a₀, D_e = %.4f Ha = %.2f эВ (к точному 0.1745: %.2f)' % (nm, Rm / a0, -Em, -Em * HA_EV, -Em / 0.1745), flush=True)
    print('эталоны: Гайтлер — Лондон из готовых (§52) 0.1150 Ha = 3.13 эВ; полный 6D-счёт на решётке (`twoe31`) 0.1730; точное 0.1745 Ha = 4.75 эВ при 1.401 a₀', flush=True)
