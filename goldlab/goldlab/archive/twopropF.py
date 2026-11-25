#!/usr/bin/env python3
"""ДВУХЧАСТИЧНЫЙ ПРОПАГАТОР С ПРОПАГАТОРОМ ФЕЙНМАНА — частица и античастица обе, ничего не выброшено.
G_F(i → j) = c·[W₊(i, j)·θ(t_j − t_i) + W₋(i, j)·θ(t_i − t_j)],  W₊ / W₋ — положительная / отрицательная части iΔ (вакуум SJ),
c — из сравнения ветви частицы с запаздывающим K (≈ −i; тот же множитель у обеих ветвей: K = c(W₊ − W₋)θ).
Пара: ψ_D(j₁, j₂) = Σ G₁(i₁ → j₁)G₂(i₂ → j₂)·X(i₁, i₂), X = f + w∘ψ на одновременных парах D (мгновенная вершина, как раньше).
Не причинно ⇒ решаем (I − A∘w)ψ = A f методом GMRES. Виртуальные пары (Z-процессы) учтены автоматически."""
import os, sys, math, time, numpy as np
os.environ.setdefault('LW', '20')
import twoprop as TP
from scipy.linalg import eigh
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres
t, x, n, I1, I2, tb, ts, Lw, rho, dl = TP.t, TP.x, TP.n, TP.I1, TP.I2, TP.tb, TP.ts, TP.Lw, TP.rho, TP.dl
M = len(I1); fwd = (t[None, :] > t[:, None]); bwd = (t[None, :] < t[:, None])
cache = {}
def GF(m):
    if m in cache: return cache[m]
    K = TP.johnston(m); lam, V = eigh(1j * (K - K.T))
    Wp = (V[:, lam > 0] * lam[lam > 0]) @ V[:, lam > 0].conj().T; Wm = -(V[:, lam < 0] * lam[lam < 0]) @ V[:, lam < 0].conj().T
    # c из ветви частицы: K ≈ c(W₊ − W₋) на t_j > t_i
    f = np.where(np.abs(t - ts) < 0.45, np.exp(-x * x / 8), 0); a = K.T @ f; b = (Wp * fwd).T @ f
    sel = (t > ts + 3) & (np.abs(x) < 5); om = np.linspace(m - 0.3, m + 0.6, 181)
    br = lambda y: np.array([(y[sel] * np.exp(-1j * w * t[sel])).sum() for w in om]); A_, B_ = br(a), br(b); c = (np.conj(B_) @ A_) / (np.conj(B_) @ B_)
    chk = np.linalg.norm(K * fwd - (c * (Wp - Wm)) * fwd) / np.linalg.norm(K * fwd)
    print(f'm = {m}: c = {c.real:+.3f}{c.imag:+.3f}i; проверка K ≈ c(W₊ − W₋) на t_j > t_i: отн. невязка {chk:.2f}'); sys.stdout.flush()
    G = c * (Wp * fwd + Wm * bwd); cache[m] = G; return G
def make_A(G1, G2):
    def A(v):
        Xs = csr_matrix((v, (I1, I2)), shape=(n, n)); Zt = (Xs.T @ G1)            # Zt[i₂, j₁] = Σ_{i₁} X[i₁, i₂]G₁[i₁, j₁]
        out = np.empty(M, complex)
        for s in range(0, M, 6000):
            sl = slice(s, s + 6000); out[sl] = (Zt[:, I1[sl]] * G2[:, I2[sl]]).sum(0)
        return out
    return A
def run(m1, m2, sgn, parity, F):
    G1, G2 = GF(m1), GF(m2); A = make_A(G1, G2)
    r = x[I1] - x[I2]; R = 0.5 * (x[I1] + x[I2]); h = (r if parity == 'odd' else 1.0) * np.exp(-r * r / (2 * 1.5 ** 2))
    if os.environ.get('SRC') == 'sal':            # удар формой основного состояния нужной чётности (Солпитер) — выбирает уровень, частоту не задаёт
        _, rg, v = TP.salpeter_vec(m1, m2, parity, 0); h = np.interp(r, rg, v) / np.abs(v).max()
    f = np.where((np.abs(t[I1] - ts) < 0.45) & (np.abs(t[I2] - ts) < 0.45), h * np.exp(-R * R / 18), 0).astype(complex)
    b = A(f)
    meas = (rho * TP.lam_pair) if os.environ.get('MEAS') == 'level' else (2 * dl * rho ** 2)   # мера вершины: уровень времени (верно) или полоса 2δ (прежняя)
    w = sgn * 1j * 4 * m1 * m2 * F * np.abs(r) / meas
    T0 = time.time(); it = [0]
    if F == 0: psi = b
    else:
        op = LinearOperator((M, M), matvec=lambda v: v - A(w * v), dtype=complex)
        def cb(rk):
            it[0] += 1
            if it[0] % 10 == 0: print(f'      итерация {it[0]}: невязка {rk:.1e}, {time.time() - T0:.0f} с', flush=True)
        psi, info = gmres(op, b, rtol=float(os.environ.get('RTOL', 1e-4)), restart=int(os.environ.get('RESTART', 60)), maxiter=int(os.environ.get('MAXR', 5)), callback=cb, callback_type='pr_norm')
        res = np.linalg.norm(op @ psi - b) / np.linalg.norm(b)
        print(f'   GMRES: итераций {it[0]}, невязка {res:.1e}, {time.time() - T0:.0f} с'); sys.stdout.flush()
    sel = (tb > ts + 1.5) & (tb < Lw - 5); tt = tb[sel]; sig = (h * np.exp(-R * R / 18))[sel] * psi[sel]
    u = (tt - tt.min()) / np.ptp(tt); win = np.where(u < 0.15, np.sin(np.pi * u / 0.3) ** 2, np.where(u > 0.85, np.sin(np.pi * (1 - u) / 0.3) ** 2, 1.0))
    om = np.linspace(m1 + m2 - 0.4, m1 + m2 + 1.2, 1601); S = np.array([abs((win * sig * np.exp(-1j * w_ * tt)).sum()) ** 2 for w_ in om])
    return [(om[i] + 0.5 * (S[i - 1] - S[i + 1]) / (S[i - 1] - 2 * S[i] + S[i + 1]) * (om[1] - om[0]) - m1 - m2, S[i] / S.max())
            for i in range(1, len(om) - 1) if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > 0.1 * S.max()]
fmt = lambda pk: ' '.join(f'{e:.3f}({h:.2f})' for e, h in pk)
if __name__ == '__main__':
    F = 0.08
    for par in ('even', 'odd'):
        print(f'(1, 1) {par}: F = 0: {fmt(run(1.0, 1.0, -1, par, 0.0))}'); sys.stdout.flush()
        for sgn in ((-1, +1) if not os.environ.get('ONLYNEG') else (-1,)):
            print(f'(1, 1) {par}: знак {sgn:+d}: {fmt(run(1.0, 1.0, sgn, par, F))}'); sys.stdout.flush()
        print('   Солпитер: ' + ' '.join(f'{e - 2:.3f}' for e in TP.salpeter(1.0, 1.0, par))); sys.stdout.flush()
