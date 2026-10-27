"""Д1.б (журнал `track31-doc` §191): тонкий Дирак из порядка — знакопеременная сумма золотых слоёв «раньше», коэффициенты выводятся сокращением старших моментов (как у Бенинкасы — Доукера), без подбора.
Слой t: Z_t(ℓ, ℓ′) = [t² − |Δy|² > 0]. Сумма Σ_i c_i Z_{t_i}, t_i = τ^{i0}, …; в Фурье векторная часть Σ c_i ∇_k B_{t_i}(k), B_t — шар; её разложение по k: член k^{2m+1} ∝ Σ c_i t_i^{K+2m+2}.
Условия: нормировка Σ c_i t_i^{K+2} = 1 и сокращение m = 1 … L − 1: Σ c_i t_i^{K+2m+2} = 0 (L слоёв — L условий, решение единственно). Вариант MOM=crys: те же условия, но моменты не
непрерывные (t^{K+2m+2}), а **сосчитанные на кристалле** (средние Σ_ℓ′ Z|Δy|^{2m+2} по меткам — «из счёта»). Тогда та же сумма даёт скалярную часть S = Σ c_i Z_{t_i}: в непрерывном
S(k) = F₀ − a·k² + 0·k⁴ + … — локальный «лапласиан» и **своя постоянная F₀ — естественный член массы, которого у Вильсона нет (там M — ручка)**.
H = i·V_c + Γ₅·S_c (оба из порядка, нормы от одной суммы). Печать по L: коэффициенты; спектр киральной части (двойники?); нули перекрытия на H без ручки и со сдвигом μ (скан для сравнения); дома нулей."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; K = int(os.environ.get('K', '4')); R0 = r_of_rho(0.24)
_, c, cp, I, w = thin_set_r(float(os.environ.get('RTHIN', R0)), k=K, rax=R0); Y = c[I]; n = len(I); ab = np.abs(Y)
G, _ = gammas(K); G = [np.array(g, complex) for g in G]; d = G[0].shape[0]
g5 = np.eye(d, dtype=complex)
for g in G: g5 = g5 @ g
g5 = g5 / np.sqrt((g5 @ g5)[0, 0]); g5 = (g5 + g5.conj().T) / 2; G5 = np.kron(np.eye(n), g5)
vert = (np.abs(ab - TAU) < 1e-6).all(1); edge = ((ab < 1e-6).sum(1) == 1) & ((np.abs(ab - TAU) < 1e-6).sum(1) == K - 1)
wall = ((np.abs(ab - 1) < 1e-6).sum(1) == 1) & ((np.abs(ab - TAU) < 1e-6).sum(1) == K - 1); cen = (ab < 1e-6).all(1)
def homes(v):
    p = (np.abs(v.reshape(n, d)) ** 2).sum(1); return '%.2f/%.2f/%.2f' % (p[vert].sum(), p[edge].sum(), p[wall].sum())
dY = Y[None, :, :] - Y[:, None, :]; d2 = (dY ** 2).sum(2)
i0 = int(os.environ.get('I0', '0')); Ls = [int(x) for x in os.environ.get('LS', '1,2,3,4').split(',')]
print('K = %d, меток %d; слои t = τ^%d, …   %.0f с' % (K, n, i0, time.time() - T0), flush=True)
for MOM in os.environ.get('MOMS', 'cont,crys').split(','):
    for L in Ls:
        ts = [TAU ** (i0 + i) for i in range(L)]; Zs = [(t * t - d2 > 1e-9).astype(float) for t in ts]
        for Z in Zs: np.fill_diagonal(Z, 0)
        if MOM == 'cont': Mm = np.array([[t ** (K + 2 * m + 2) for t in ts] for m in range(L)])
        else: Mm = np.array([[(Z * d2 ** (m + 1)).sum(1).mean() for Z in Zs] for m in range(L)])
        rhs = np.zeros(L); rhs[0] = 1; cc = la.solve(Mm, rhs)
        Zc = sum(ci * Z for ci, Z in zip(cc, Zs)); a_norm = (Zc * d2).sum(1).mean() / K          # Σ c Z |Δ|²/K — коэффициент при k в векторной части (средний)
        V = sum(np.kron(Zc * dY[:, :, a], G[a]) for a in range(K)); Hc = 1j * V / a_norm; Hc = (Hc + Hc.conj().T) / 2
        e = la.eigvalsh(Hc); ae = np.sort(np.abs(e)); hist, _ = np.histogram(ae / ae.max(), bins=10, range=(0, 1))
        S = Zc / a_norm; F0 = S.sum(1)
        if os.environ.get('DIAG'): S = S - np.diag(F0)                                          # «лапласиан порядка»: S·1 = 0 (как постоянная у Бенинкасы — Доукера — выводится, не выбирается)
        print('[%s] L = %d: c = %s; киральная часть: |λ| низшие %s, max %.2f, гистограмма %s; F₀ (своя постоянная) по меткам: среднее %.3f, вершины %.3f, рёбра %.3f, стена %.3f'
              % (MOM, L, ' '.join('%+.4g' % x for x in cc), ' '.join('%.3f' % x for x in ae[:8:2]), ae.max(), ' '.join(str(x) for x in hist), F0.mean(), F0[vert].mean(), F0[edge].mean(), F0[wall].mean()), flush=True)
        for mu in [0.0] + [float(x) for x in os.environ.get('MU', '').split(',') if x]:
            H = Hc + np.kron(S - mu * np.eye(n), g5); H = (H + H.conj().T) / 2; ee, UU = la.eigh(H); Sg = (UU * np.sign(ee)) @ UU.conj().T
            A = G5 @ Sg; A = A + A.conj().T; ea, Va = la.eigh(A); nz = int((ea < -2 + 1e-7).sum())
            print('      μ = %.3f: нулей перекрытия %d (следующий D†D %.4f); дом (верш/сер.рёбер/стена) %s; min|λ(H)| %.4f   %.0f с' % (mu, nz, ea[nz] + 2, homes(Va[:, 0]) if nz else '—', np.abs(ee).min(), time.time() - T0), flush=True)
print('Д1.б: готово   %.0f с' % (time.time() - T0))
