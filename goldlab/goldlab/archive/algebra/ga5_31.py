"""А1′: G на самом 10-координатном кристалле — молекулы горизонта против Калуцы — Клейна, в одних единицах мира (журнал `track31-doc` §98).
Молекулы горизонта (Бартон и др., прибор `ga1_31.count`, конус — все 9 пространственных координат, тонкие — в слое): S = N ⇒ ℓ_P² = A/(4N) (A — поперечная площадь по толстым x², x³).
Калуца — Клейн (Б3): α⁻¹(шаг) = ⟨y′²⟩/(4ℓ_P²) ⇒ ℓ_P² = ⟨y′²⟩/(4α⁻¹). Оба — в единицах мира, без «шага»: если картина одна, N/A = α⁻¹/⟨y′²⟩.
Бусты — только по толстым координатам (тонкие внутренние); эталон тем же прибором — 4D-кристалл той же 4D-плотности (`ga1_31`)."""
import os, sys, math, time, itertools, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from goldlab.core import crystal
from ga1_31 import count, lorentz
from b3_31 import exact, r_for

def count_thick(X, D, L):
    """как `ga1_31.count`, но поперечник — только толстые x², x³ (тонкие — внутренние, весь слой)."""
    t, x = X[:, 0], X[:, 1]; tr = np.abs(X[:, 2:4]).max(1); past = np.nonzero(t < 0)[0]; Xp = X[past]
    cand = past[(x[past] > t[past]) & (tr[past] < L / 2) & (t[past] > -D) & (x[past] < D)]; N = 0; ones = 0
    for i in cand:
        d = Xp - X[i]; fut = (d[:, 0] > 0) & (d[:, 0] ** 2 - (d[:, 1:] ** 2).sum(1) > 1e-12)
        k = np.count_nonzero(fut)
        if k == 1:
            ones += 1; j = past[np.nonzero(fut)[0][0]]
            if x[j] < t[j]: N += 1
    return N, ones, len(cand)

if __name__ == '__main__':
    T0 = time.time(); NS = int(os.environ.get('NS', '8')); D = float(os.environ.get('DD', '1.2')); L = float(os.environ.get('LT', '3.6')); eta = float(os.environ.get('ETA', '0.3'))
    for rho, w in [(float(a), float(b)) for a, b in (x.split(':') for x in os.environ.get('CASES', '0.5:2,1:2').split(','))]:
        e = exact(rho, w); r = r_for(rho, 10); Ns = []
        for s in range(NS):
            rs = np.random.default_rng(300 + s); Lam = lorentz(rs, eta); off = rs.uniform(0, 0.3)
            # точная оболочка: прообраз области (t ∈ [−D − 0.3, 0] + сдвиг, |x¹| < D + 0.6, |x²,³| < L/2 + D + 0.6) под бустом
            lo_ = np.array([-D - 0.3 + off, -D - 0.6, -L / 2 - D - 0.6, -L / 2 - D - 0.6]); hi_ = np.array([off, D + 0.6, L / 2 + D + 0.6, L / 2 + D + 0.6])
            corners = np.array(list(itertools.product(*zip(lo_, hi_)))) @ np.linalg.inv(Lam).T; blo, bhi = corners.min(0) - 0.05, corners.max(0) + 0.05
            X = crystal([(blo[k], bhi[k]) for k in range(4)] + [(-w / 2, w / 2)] * 6, r); Y = X.copy(); Y[:, :4] = X[:, :4] @ Lam.T; Y[:, 0] -= off
            sel = (Y[:, 0] < 0) & (Y[:, 0] > -D - 0.3) & (np.abs(Y[:, 1]) < D + 0.6) & (np.abs(Y[:, 2:4]).max(1) < L / 2 + D + 0.6); Y = Y[sel]
            N, ones, nc = count_thick(Y, D, L)
            Ns.append(N); print('   мир %d: событий %d, молекул %d   %.0f с' % (s, len(Y), N, time.time() - T0), flush=True)
        A = L * L; nA = np.mean(Ns) / A; dn = np.std(Ns) / math.sqrt(NS) / A
        for ainv in (46.0, 49.3):
            print('А1′. ρ = %g, слой w = %g (алфавит %d, событий на 4-объём %.0f, шаг 4D ā₄ = %.3f): молекул горизонта на площадь мира N/A = %.1f ± %.1f ⇒ ℓ_P (молекулы) = %.4f; '
                  'Калуца — Клейн при α⁻¹ = %.1f: α⁻¹/⟨y′²⟩ = %.1f ⇒ ℓ_P (связи) = %.4f; отношение ℓ_P(связи)/ℓ_P(молекулы) = %.2f; ā₄/ℓ_P: %.2f (молекулы), %.2f (связи)'
                  % (rho, w, e['alph'], e['rho4'], e['a4'], nA, dn, math.sqrt(1 / (4 * nA)), ainv, ainv / e['y2'], math.sqrt(e['y2'] / (4 * ainv)), math.sqrt(e['y2'] / (4 * ainv)) / math.sqrt(1 / (4 * nA)),
                     e['a4'] / math.sqrt(1 / (4 * nA)), e['a4'] / math.sqrt(e['y2'] / (4 * ainv))), flush=True)
