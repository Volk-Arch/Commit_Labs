"""B7.3 счётом (журнал `track31-doc` §218): энергия перекоса окна на полном операторе порядка — модель 1 + 2 (одна толстая пространственная ось — золотая цепочка, две тонкие; K = 2 ≡ 2 mod 4 —
канал массы есть, §203). Событие (x, ℓ): x ∈ Z[τ] толстая, ℓ — тонкая метка; есть ⟺ (x′ − δ·φ(ℓ))² + |y′_ℓ|² < R² (общий шар окна; перекос — сдвиг центра по толстой тени, свой у каждой
метки). Оператор — рецепт 1+1 (§192): координата — счёт вдоль нити, синк-производная (−1)^{j−k}/(j − k); толстые нити — при фиксированной метке, тонкие — при фиксированной толстой точке;
H = σ₁⊗iD_x + σ₂⊗iD₁ + σ₃⊗iD₂. Энергия моря на событие E = −½Σ|λ|/N. Ансамбль — разные куски цепочки (общий сдвиг, канон 11). Без ручек: R = r(ρ* = 0.24), δ — переменная.
Контроль: φ = const — перенос окна, должен дать ΔE ≈ 0 (в пределах разброса ансамбля). Теорема-ожидание: энергия по отдельным толстым точкам от перекоса не зависит (объёмы шаров те же) —
перекос виден только в смешанной структуре (толстое × тонкое); печатается и она: доля совпадений «метка есть в x и в соседней x⁺»."""
import os, sys, math, time, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab.core import numbers
from k10_31 import thin_set_r, r_of_rho
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2
R = float(os.environ.get('RW', r_of_rho(0.24))); L = float(os.environ.get('L', '40')); NENS = int(os.environ.get('NENS', '6'))
_, c, cp, I, _w = thin_set_r(R, k=2, rax=r_of_rho(0.24)); Y = c[I]; Yp = cp[I]; y2 = (Yp ** 2).sum(1); nl = len(I); ab = np.abs(Y)
def typ(r): return (int((r < 1e-6).sum()), int((np.abs(r - 1 / TAU) < 1e-6).sum()), int((np.abs(r - 1) < 1e-6).sum()), int((np.abs(r - TAU) < 1e-6).sum()))
tl = [typ(r_) for r_ in ab]; types = sorted(set(tl)); tid = np.array([types.index(t_) for t_ in tl])
s1 = np.array([[0, 1], [1, 0]], complex); s2 = np.array([[0, -1j], [1j, 0]]); s3 = np.diag([1., -1.]).astype(complex)
xs_all, xps_all = numbers(-5.0, 5.0 + L + float(os.environ.get('XSPAN', '40')), -R - 3.0, R + 3.0); o = np.argsort(xs_all); xs_all, xps_all = xs_all[o], xps_all[o]   # запас по тени: перекошенные окна меток выходят за |x′| < R (без запаса события обрезались — ложный ΔN)
def sinc_thread(idx, rows, cols, vals):
    for a_, p in enumerate(idx):
        for b_, q in enumerate(idx):
            if a_ != b_: rows.append(p); cols.append(q); vals.append((-1) ** (a_ - b_) / (a_ - b_))
def build(x0, phi, delta):
    sel = (xs_all >= x0) & (xs_all < x0 + L); xs = xs_all[sel]; xp = xps_all[sel]
    pres = (xp[:, None] - delta * phi[None, :]) ** 2 + y2[None, :] < R * R          # [толстая точка, метка]
    ev = np.argwhere(pres); N = len(ev); num = -np.ones(pres.shape, int); num[pres] = np.arange(N)
    Dx = ([], [], []); D1 = ([], [], []); D2 = ([], [], [])
    for l in range(nl):                                                              # толстые нити: при фиксированной метке
        idx = num[pres[:, l], l]; sinc_thread(list(idx), *Dx)
    for xi in range(len(xs)):                                                        # тонкие нити: при фиксированной толстой точке
        ls = np.where(pres[xi])[0]
        for ax, D in ((0, D1), (1, D2)):
            other = I[ls, 1 - ax]
            for v in np.unique(other):
                g = ls[other == v]; g = g[np.argsort(c[I[g, ax]])]; sinc_thread(list(num[xi, g]), *D)
    def M(D):
        A = np.zeros((N, N)); A[np.array(D[0], int), np.array(D[1], int)] = D[2]; return A
    H = (0.0 if os.environ.get('THINONLY') else np.kron(1j * M(Dx), s1)) + np.kron(1j * M(D1), s2) + np.kron(1j * M(D2), s3); H = (H + H.conj().T) / 2   # THINONLY=1 — без толстых нитей (энергия по отдельным точкам)
    # смешанная структура: доля пар (метка ℓ в x и в следующей толстой точке x⁺) — по меткам одной тонкой нити
    co = (pres[:-1] & pres[1:]).sum() / max(pres[:-1].sum(), 1)
    return H, N, co, pres
def energy(x0, phi, delta):
    H, N, co, pres = build(x0, phi, delta); e = la.eigvalsh(H); return -0.5 * np.abs(e).sum(), N, co, np.sort(np.abs(e))[:4]
print('модель 1 + 2: R = %.4f, тонких меток %d (типов %d: %s); цепочка длиной %g, ансамбль %d кусков   %.0f с'
      % (R, nl, len(types), ' '.join('%d%d%d%d' % t for t in types), L, NENS, time.time() - T0), flush=True)
rng = np.random.default_rng(1); X0 = rng.uniform(0, float(os.environ.get('XSPAN', '40')), NENS)   # XSPAN ≫ L — куски не перекрываются (независимые члены ансамбля)
profs = [('постоянный', np.ones(nl)), ('радиальный |y′|²', y2 - y2.mean())] + ([('тип %d%d%d%d' % types[t], (tid == t) - (tid == t).mean()) for t in range(len(types)) if '%d%d%d%d' % types[t] in os.environ.get('FEW')] if os.environ.get('FEW') else [('тип %d%d%d%d' % types[t], (tid == t) - (tid == t).mean()) for t in range(len(types))])
DS = [float(x) for x in os.environ.get('DS', '0.1,0.2,0.4').split(',')]
base = [energy(x0, np.zeros(nl), 0.0) for x0 in X0]
print('δ = 0: энергия на событие %s; событий %s; совпадение «x, x⁺» %.4f; наим. |λ| (кусок 1) %s   %.0f с'
      % (' '.join('%.4f' % (b[0] / b[1]) for b in base), ' '.join('%d' % b[1] for b in base), np.mean([b[2] for b in base]), ' '.join('%.3f' % v for v in base[0][3]), time.time() - T0), flush=True)
for nm, phi in profs:
    phi = phi / np.sqrt((phi ** 2).mean()) if np.ptp(phi) > 0 else phi
    out = []
    for dl in DS:
        r_ = [energy(x0, phi, dl) for x0 in X0]
        dE = np.array([(a[0] - b[0]) for a, b in zip(r_, base)]); dN = np.array([a[1] - b[1] for a, b in zip(r_, base)])
        epe = np.array([a[0] / a[1] - b[0] / b[1] for a, b in zip(r_, base)]); dco = np.mean([a[2] - b[2] for a, b in zip(r_, base)])
        out.append('δ=%g: ΔE/событие %+.5f ± %.5f, ΔN %+.1f, Δсовп. %+.4f, наим.|λ| %.3f' % (dl, epe.mean(), epe.std() / np.sqrt(len(epe)), dN.mean(), dco, np.mean([a[3][0] for a in r_])))
    print('%-18s %s   %.0f с' % (nm, ' | '.join(out), time.time() - T0), flush=True)
print('перекос окна 1 + 2: готово   %.0f с' % (time.time() - T0))
