"""Движок мира, опыт 1: водород, собранный один раз, переносится готовым в опыт с полем — поляризуемость (журнал `track31-doc` §50).
 1. Предмет «водород 1s» собирается движком (`engine31.build_hydrogen`) и сохраняется (или берётся готовый, если уже собран).
 2. Опыт берёт ГОТОВЫЙ предмет (не пересобирает), медленно включает однородное поле F (рампа sin², время T ≫ 1/ΔE), ведёт во времени теми же правилами
    и меряет наведённый диполь: α_d = κ·(−Δ⟨z⟩/F) (поле F·z действует на заряд e = √κ) (после выдержки, среднее по колебаниям).
 3. Эталоны: тем же прибором — статический ответ на той же решётке (уравнение Штернхаймера (H − E₀)ψ₁ = −(z − ⟨z⟩)ψ₀, α = −2κ⟨ψ₀|z|ψ₁⟩);
    непрерывный — 4.5 a₀³ (водород, нерелятивистский)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import engine31 as E
from scipy.sparse.linalg import cg, LinearOperator

if __name__ == '__main__':
    T0 = time.time(); N = int(os.environ.get('NE', '56')); m = 1.0; kap = float(os.environ.get('KAP', '0.25'))
    psi0, obj = E.load('H1s', N, m, kap); built = False
    if psi0 is None: psi0, obj = E.build_hydrogen(N, m, kap); built = True
    print('предмет «%s»: %s (N = %d, a₀ = %.1fā, коробка %.1f a₀), E₁s = %.6f (Ридберг тем же m, κ: %.6f), отпечаток %s; правила: %s   %.0f с'
          % (obj['kind'], 'собран сейчас' if built else 'взят готовым (собран %s)' % obj['made'], N, obj['a0'], N / obj['a0'], obj['E'], -0.5 * m * kap ** 2, obj['fp'], '; '.join(obj['rules']), time.time() - T0), flush=True)
    W = E.World(N, m, kap); V = W.V_nucleus(); z = W.X[..., 2].astype(float)
    # 3. эталон тем же прибором: Штернхаймер на той же решётке
    Hf = W.H(V); E0 = obj['E']; zbar = float((psi0 ** 2 * z).sum())
    A = LinearOperator((N ** 3,) * 2, matvec=lambda v: (Hf(v).real - E0 * v) + psi0.ravel() * (psi0.ravel() @ v), dtype=float)   # + проектор на ψ₀ (снимает вырождение)
    rhs = -((z - zbar) * psi0).ravel(); rhs -= psi0.ravel() * (psi0.ravel() @ rhs)
    psi1, info = cg(A, rhs, rtol=1e-10, maxiter=4000); a_st = -2 * kap * float(((z - zbar) * psi0).ravel() @ psi1)   # поле действует на заряд e = √κ: α_d = κ·(−δ⟨z⟩/F)
    a0 = obj['a0']; print('эталон тем же прибором (статический, Штернхаймер на той же решётке): α = %.2f ā³ = %.4f a₀³ (непрерывный 4.5 a₀³)   %.0f с' % (a_st, a_st / a0 ** 3, time.time() - T0), flush=True)
    # 2. опыт: готовый атом в медленно включаемом поле
    F0 = float(os.environ.get('F0', '2e-5')); Tr = float(os.environ.get('TR', '400')); Th = float(os.environ.get('TH', '200')); dt = float(os.environ.get('DT', '0.25'))
    Ft = lambda t: F0 * (math.sin(0.5 * math.pi * min(t, Tr) / Tr) ** 2)
    Vt = lambda t: V + Ft(t) * z
    psi, rec = W.evolve(psi0.astype(complex), Vt, 0.0, Tr + Th, dt, measure=lambda p: float((np.abs(p) ** 2 * z).sum()), every=20)
    hold = [d for t, d in rec if t > Tr]; dz = np.mean(hold) - zbar; a_dyn = -kap * dz / F0
    print('опыт: готовый атом, поле включено за T = %g (ΔE₁s→2p ≈ %.4f, 1/ΔE = %.0f), выдержка %g: ⟨z⟩ − ⟨z⟩₀ = %.3e, α = κ·(−Δ⟨z⟩/F) = %.2f ā³ = %.4f a₀³; '
          'к эталону тем же прибором %.4f; норма %.10f   %.0f с' % (Tr, 0.375 * m * kap ** 2, 1 / (0.375 * m * kap ** 2), Th, dz, a_dyn, a_dyn / a0 ** 3, a_dyn / a_st, float((np.abs(psi) ** 2).sum()), time.time() - T0), flush=True)
    print('правила движка (что из порядка, что руками):', flush=True)
    for nm, what, kind, ref in E.RULES: print('   [%s] %s — %s (%s)' % (kind, nm, what, ref), flush=True)
