#!/usr/bin/env python3
"""ДВУХЧАСТИЧНЫЙ ПРОПАГАТОР НА ЗОЛОТОМ КРИСТАЛЛЕ 1+1 и спектр пары («позитроний»).
ψ(j₁, j₂) = Σ K₁(i₁ → j₁)·K₂(i₂ → j₂)·X(i₁, i₂),  X = f + w∘ψ  (лестница),
K — пропагатор Джонстона частицы (m₁ или m₂), w — мгновенная вершина на «одновременных» парах |t₁ − t₂| < δ:
w = s·i·4m₁m₂·V(x₁ − x₂)/(2δρ²), V = F|r| (в 1+1 кулоновское поле не имеет своих степеней свободы — взаимодействие мгновенно).
Пары обрабатываются по возрастанию среднего времени; Y = X·K₂ обновляется по строке. Спектр пары — частота ветви
e^{+iEt̄} с весом формы удара по r = x₁ − x₂. Сравнение: уравнение Солпитера [√(p² + m₁²) + √(p² + m₂²) + F|r|]ψ = Eψ и Эйри с μ."""
import os, sys, math, time, numpy as np
from scipy.special import ai_zeros
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
sys.argv = _a
rho, Lw = 4.0, float(os.environ.get('LW', 20)); F = float(os.environ.get('FF', 0.08)); dl = float(os.environ.get('DL', 0.3)); Rmax = 10.0
X = CH.sym_world(rho, Lw).X; X = X[np.argsort(X[:, 0], kind='stable')]; t, x = X[:, 0], X[:, 1]; n = len(X)
d = X[None, :, :] - X[:, None, :]; Cm = (d[..., 0] > np.abs(d[..., 1]) + 1e-12).astype(float); del d
def johnston(m):
    Phi = 0.5 * Cm; return np.linalg.solve((np.eye(n) - (-m * m / rho) * Phi).T, Phi.T).T
I1, I2 = np.nonzero((np.abs(t[:, None] - t[None, :]) < dl) & (np.abs(x[:, None] - x[None, :]) < Rmax))
if os.environ.get('NOSELF'):                       # без пар «событие с самим собой» (обе частицы в одной точке)
    keep = I1 != I2; I1, I2 = I1[keep], I2[keep]
tb = 0.5 * (t[I1] + t[I2]); o = np.argsort(tb, kind='stable'); I1, I2, tb = I1[o], I2[o], tb[o]
# мера мгновенной вершины: ∫dt₂δ(t₁ − t₂)∫dx₂ ↔ Σ по событиям того же уровня времени / (ρ·Δt_уровня), Δt — половина расстояния до соседних уровней
_lv = np.unique(np.round(t, 9)); _gap = np.diff(_lv); _half = 0.5 * (np.r_[_gap[0], _gap] + np.r_[_gap, _gap[-1]])
lam_ev = rho * _half[np.searchsorted(_lv, np.round(t, 9))]          # «линейная плотность» уровня события (на единицу длины)
lam_pair = lam_ev[I1]
ts = -Lw + 7
print(f'событий {n}; одновременных пар {len(I1)}; F = {F}, δ = {dl}'); sys.stdout.flush()
def run(m1, m2, sgn, parity, s_rel=1.5, s_cm=3.0):
    K1, K2 = johnston(m1), johnston(m2)
    r = x[I1] - x[I2]; R = 0.5 * (x[I1] + x[I2])
    h = (r if parity == 'odd' else 1.0) * np.exp(-r * r / (2 * s_rel ** 2))
    src = (np.abs(t[I1] - ts) < 0.45) & (np.abs(t[I2] - ts) < 0.45)
    Xm = np.zeros((n, n), complex); Xm[I1[src], I2[src]] = (h * np.exp(-R * R / (2 * s_cm ** 2)))[src]
    Y = Xm @ K2
    w = sgn * 1j * 4 * m1 * m2 * F * np.abs(r) / (2 * dl * rho ** 2)
    psi = np.zeros(len(I1), complex)
    for k in range(len(I1)):
        a, b = I1[k], I2[k]
        psi[k] = K1[:, a] @ Y[:, b]
        add = w[k] * psi[k]
        Xm[a, b] += add; Y[a, :] += add * K2[b, :]
    # спектр ветви (+,+) с весом формы удара
    sel = (tb > ts + 1.5) & (tb < Lw - 5); tt = tb[sel]; sig = (h * np.exp(-R * R / (2 * s_cm ** 2)))[sel] * psi[sel]
    u = (tt - tt.min()) / np.ptp(tt); win = np.where(u < 0.15, np.sin(np.pi * u / 0.3) ** 2, np.where(u > 0.85, np.sin(np.pi * (1 - u) / 0.3) ** 2, 1.0))
    om = np.linspace(m1 + m2 - 0.4, m1 + m2 + 1.2, 1601); S = np.array([abs((win * sig * np.exp(-1j * w_ * tt)).sum()) ** 2 for w_ in om])
    pk = [(om[i] + 0.5 * (S[i - 1] - S[i + 1]) / (S[i - 1] - 2 * S[i] + S[i + 1]) * (om[1] - om[0]), S[i] / S.max())
          for i in range(1, len(om) - 1) if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > 0.1 * S.max()]
    return pk, np.ptp(tt), np.abs(psi).max()
def salpeter(m1, m2, parity, nlev=3):
    N, L = 1024, 60.0; rg = (np.arange(N) - N // 2) * (L / N); p = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    om = np.sqrt(p * p + m1 * m1) + np.sqrt(p * p + m2 * m2); col = np.real(np.fft.ifft(om))
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N; H = col[idx] + np.diag(F * np.abs(rg))
    E, V = np.linalg.eigh(H); out = []
    for k in range(len(E)):
        v = V[:, k]; sym = np.dot(v[1:], v[1:][::-1]) / np.dot(v[1:], v[1:])
        if (sym > 0) == (parity == 'even'): out.append(E[k])
        if len(out) == nlev: break
    return out
def salpeter_vec(m1, m2, parity, k=0):
    """k-й уровень нужной чётности уравнения Солпитера: (энергия, r-сетка, волновая функция)."""
    N, L = 1024, 60.0; rg = (np.arange(N) - N // 2) * (L / N); p = 2 * np.pi * np.fft.fftfreq(N, d=L / N)
    om = np.sqrt(p * p + m1 * m1) + np.sqrt(p * p + m2 * m2); col = np.real(np.fft.ifft(om))
    idx = (np.arange(N)[:, None] - np.arange(N)[None, :]) % N; H = col[idx] + np.diag(F * np.abs(rg))
    E, V = np.linalg.eigh(H); found = []
    for j in range(len(E)):
        v = V[:, j]; sym = np.dot(v[1:], v[1:][::-1]) / np.dot(v[1:], v[1:])
        if (sym > 0) == (parity == 'even'): found.append((E[j], rg, v))
        if len(found) > k: return found[k]
az, azp, _, _ = ai_zeros(3)
if __name__ == '__main__':
    for m1, m2 in ((1.0, 1.0), (0.7, 1.4)):
        mu = m1 * m2 / (m1 + m2)
        for parity in ('even', 'odd'):
            T0 = time.time()
            for sgn in ((+1, -1) if (m1, m2, parity) == (1.0, 1.0, 'even') else (SGN,)):
                pk, T, amax = run(m1, m2, sgn, parity)
                lab = f'знак {sgn:+d}' if (m1, m2, parity) == (1.0, 1.0, 'even') else ''
                print(f'm = ({m1}, {m2}), μ = {mu:.3f}, {"чётные" if parity == "even" else "нечётные"} {lab}: окно {T:.0f}; пики E − m₁ − m₂: ' + ' '.join(f'{e - m1 - m2:.3f}({h:.2f})' for e, h in pk) + f';  |ψ|max {amax:.1e}; {time.time() - T0:.0f} с')
                sys.stdout.flush()
                if (m1, m2, parity) == (1.0, 1.0, 'even'):
                    if sgn == +1: pk_plus = pk
                    else: pk_minus = pk
            if (m1, m2, parity) == (1.0, 1.0, 'even'):
                # выбор знака: тот, при котором основной пик ближе к Солпитеру (без подгонки величины)
                ref = salpeter(m1, m2, 'even')[0] - m1 - m2
                bestd = lambda pk: min([abs(e - m1 - m2 - ref) for e, _ in pk] or [9])
                SGN = +1 if bestd(pk_plus) < bestd(pk_minus) else -1; print(f'   выбран знак {SGN:+d}')
            sal = [e - m1 - m2 for e in salpeter(m1, m2, parity)]; nr = [(F * F / (2 * mu)) ** (1 / 3) * z for z in (-azp if parity == 'even' else -az)]
            print(f'   Солпитер: ' + ' '.join(f'{e:.3f}' for e in sal) + ';  Эйри с μ: ' + ' '.join(f'{e:.3f}' for e in nr)); sys.stdout.flush()
