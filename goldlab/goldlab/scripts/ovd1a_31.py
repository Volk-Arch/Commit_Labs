"""Д1.а (журнал `track31-doc` §190): тонкий Дирак **из порядка** — без Вильсона и без M как ручки. Срез — метки тонкого окна (K осей; K = 4 — быстро, плотно).
Отношение «раньше» через слой собственного времени t: Z_t(ℓ, ℓ′) = [t² − |y_ℓ′ − y_ℓ|² > 0] (как ζ_t §184). В непрерывном Z_t — шар радиуса t: его Фурье F_t(k) = F_t(0) − c·k² + … (скалярная часть,
«лапласиан порядка»), а векторная часть Σ Z_t·(y′ − y) ↔ i k·F′ — производная. Отсюда два оператора порядка:
  V_t = Σ_a (Z_t ∘ Δy_a) ⊗ Γ_a  (антиэрмитов; iV_t — «дираковская» часть, антикоммутирует с Γ₅ — киральна),
  S_t = Z_t / F_t(0) ⊗ 1        (скалярная часть: роль, которую у Вильсона играет член r·Δ, — но здесь её даёт порядок сам).
H_t(μ) = iV_t/N + Γ₅(S_t − μ). Вопросы: (1) спектр киральной части iV_t: есть ли лёгкие моды, двойники, где живут; (2) общие ли нижние моды у разных t (один оператор?);
(3) перекрытие на H_t(μ): при каких μ есть нули, сколько, где живут — против Вильсона на том же окне (4 нуля, вершины); естественное μ из порядка — ☐ (печатается μ = F_t(0)-норма)."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho
from worldgen31 import gammas
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; K = int(os.environ.get('K', '4')); R0 = r_of_rho(0.24)
_, c, cp, I, w = thin_set_r(float(os.environ.get('RTHIN', R0)), k=K, rax=R0); Y = c[I]; n = len(I); ab = np.abs(Y)
G, _ = gammas(K); G = [np.array(g, complex) for g in G]; d = G[0].shape[0]
g5 = np.eye(d, dtype=complex)
for g in G: g5 = g5 @ g
g5 = g5 / np.sqrt((g5 @ g5)[0, 0]); g5 = (g5 + g5.conj().T) / 2
print('K = %d осей, меток %d, спинор %d; Γ₅² − 1 = %.1e; {Γ₅, Γ_a} = %.1e   %.0f с' % (K, n, d, np.abs(g5 @ g5 - np.eye(d)).max(), max(np.abs(g5 @ g + g @ g5).max() for g in G), time.time() - T0), flush=True)
vert = (np.abs(ab - TAU) < 1e-6).all(1); edge = ((ab < 1e-6).sum(1) == 1) & ((np.abs(ab - TAU) < 1e-6).sum(1) == K - 1)
wall = ((np.abs(ab - 1) < 1e-6).sum(1) == 1) & ((np.abs(ab - TAU) < 1e-6).sum(1) == K - 1); cen = (ab < 1e-6).all(1)
def homes(v):
    p = (np.abs(v.reshape(n, d)) ** 2).sum(1); return '%.2f/%.2f/%.2f/%.2f' % (p[vert].sum(), p[edge].sum(), p[wall].sum(), p[cen].sum())
dY = Y[None, :, :] - Y[:, None, :]; d2 = (dY ** 2).sum(2)
G5 = np.kron(np.eye(n), g5)
lowsub = {}
for t in [float(x) for x in os.environ.get('TS', '%r,%r,%r' % (TAU, TAU ** 2, TAU ** 3)).split(',')]:
    Z = (t * t - d2 > 1e-9).astype(float); np.fill_diagonal(Z, 0); F0 = Z.sum(1).mean()
    V = sum(np.kron(Z * dY[:, :, a], G[a]) for a in range(K)); Hc = 1j * V / F0; Hc = (Hc + Hc.conj().T) / 2
    e, U = la.eigh(Hc); o = np.argsort(np.abs(e)); e = e[o]; U = U[:, o]
    ch = [float(np.real(U[:, q].conj() @ G5 @ U[:, q])) for q in range(8)]
    print('t = %.3f: доля «раньше» %.3f, F(0) = %.1f; киральная часть iV: |λ| низшие %s; |λ|_max %.3f; Γ₅ низших %s; дома (верш/сер.рёбер/стена/центр) %s   %.0f с'
          % (t, Z.mean(), F0, ' '.join('%.4f' % x for x in np.abs(e[:12])), np.abs(e).max(), ' '.join('%+.2f' % x for x in ch), '  '.join(homes(U[:, q]) for q in range(4)), time.time() - T0), flush=True)
    hist, _ = np.histogram(np.abs(e) / np.abs(e).max(), bins=10, range=(0, 1)); print('   гистограмма |λ|/max (10 корзин): %s' % ' '.join(str(x) for x in hist), flush=True)
    lowsub[t] = U[:, :int(os.environ.get('NLOW', '16'))]
    S = Z / F0
    if os.environ.get('MU', ''):
        for mu in [float(x) for x in os.environ['MU'].split(',')]:
            H = Hc + np.kron(S - mu * np.eye(n), g5); H = (H + H.conj().T) / 2; ee, UU = la.eigh(H); Sg = (UU * np.sign(ee)) @ UU.conj().T
            A = G5 @ Sg; A = A + A.conj().T; ea, Va = la.eigh(A); nz = int((ea < -2 + 1e-7).sum())
            hz = homes(Va[:, 0]) if nz else '—'
            print('   μ = %.3f: нулей перекрытия %d (следующий уровень D†D %.4f); дом первого нуля %s; min|λ(H)| %.4f' % (mu, nz, ea[nz] + 2, hz, np.abs(ee).min()), flush=True)
ts = sorted(lowsub)
for i in range(len(ts) - 1):
    s = la.svdvals(lowsub[ts[i]].conj().T @ lowsub[ts[i + 1]]); print('общность нижних %d мод t = %.2f и %.2f: косинусы %s' % (len(s), ts[i], ts[i + 1], ' '.join('%.2f' % x for x in s[:8])), flush=True)
print('Д1.а: готово   %.0f с' % (time.time() - T0))
