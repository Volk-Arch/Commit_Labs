"""К7о: защищает ли «перекрытие» (оператор Гинспарга — Вильсона) лёгкие моды тонкого фермиона (журнал `track31-doc` §151).
Вильсон: масса 4D-моды = |λ| тонкого H(M) = H₀ − M·Γ₇ − Σε_j·P_j; безмассова только при настройке M = M*. Перекрытие: D = 1 + Γ₇·sign(H(M)) — точная решёточная
киральность (Γ₇D + DΓ₇ = DΓ₇D); если у D есть точные нули при M в целом интервале и при возмущениях (неравное спаривание), лёгкие моды защищены, и массы приходят
только от того, что ломает киральность (Хиггс). Печать по фонам ε (общий 0.01; S₃ → S₂ при ρ) и M: низшие |λ| Вильсона и низшие сингулярные числа D по видам тройки."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
def run(eps, M):
    lowW = {0: [], 1: [], 2: [], -1: []}; lowO = {0: [], 1: [], 2: [], -1: []}; nz = {0: 0, 1: 0, 2: 0, -1: 0}; ia = {0: 0, 1: 0, 2: 0, -1: 0}; isg = {0: 0, 1: 0, 2: 0, -1: 0}
    for kk, (h0, g7, _) in blk.items():
        Hs = h0 - M * g7 - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])); Hs = (Hs + Hs.conj().T) / 2
        e, U = la.eigh(Hs); V = (U * np.sign(e)) @ U.conj().T; Dov = np.eye(len(e)) + g7 @ V
        sv = la.svdvals(Dov); s_ = spec_of[kk]; j = s_[0] if len(s_) == 1 else -1
        lowW[j] += list(np.sort(np.abs(e))[:8]); lowO[j] += list(np.sort(sv)[:8]); nz[j] += int((sv < 1e-9).sum()); ind = 0.5 * (int((e < 0).sum()) - int((e > 0).sum())) + 0.5 * float(np.real(np.trace(g7))); ia[j] += abs(ind); isg[j] += ind; ir[kk] = ind
    f = lambda L: ' '.join('%.1e' % x for x in np.sort(L)[:3])
    return ' | '.join('вид%d: W %s; D %s' % (j, f(lowW[j]), f(lowO[j])) for j in range(3)) + ' | прочие: W %s; D %s' % (f(lowW[-1]), f(lowO[-1])) + ' | точных нулей D: виды %d/%d/%d, прочие %d; Σ|индекс сектора|: %g/%g/%g, прочие %g; Σиндексов %g/%g/%g/%g' % (nz[0], nz[1], nz[2], nz[-1], ia[0], ia[1], ia[2], ia[-1], isg[0], isg[1], isg[2], isg[-1])
u1 = np.array([1, 1, -2]) / math.sqrt(6); ir = {}
for rho in [float(x) for x in os.environ.get('RHOS', '0,0.2').split(',')]:
    eps = 0.01 + rho * u1
    for M in [float(x) for x in os.environ.get('MS', '11.7195,12.0,12.5,4.7653,6.0').split(',')]:
        print('ρ = %.2f, M = %.4f: %s   %.0f с' % (rho, M, run(eps, M), time.time() - T0), flush=True)
print('К7о-итог. готово')
