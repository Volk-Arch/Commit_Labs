"""Ступень 6г (журнал `track31-doc` §184): M как 4D-конденсат — энергия 4D-вакуума как функция массы стенки (Коулман — Вайнберг по всей тонкой башне).
Каждый уровень λ_n(M) тонкого оператора H(M) — 4D-фермион массы |λ_n|; вклад в энергию вакуума (евклидово, на 4-объём): −2·f(|λ_n|), f(m) = ∫_{|p|<Λ} d⁴p/(2π)⁴ ln(p² + m²) (Λ = π — шаг).
V(M) = −Σ_n f(|λ_n(M)|) (+ const). Смотрим: монотонна ли V, есть ли минимумы, где они относительно полос (одно семейство M ≈ 5–11.7, тройка ≳ 11.7); отдельно — вклад лёгких мод (|λ| < 0.5)
— он и несёт «неаналитику» у нуль-точек. ρ = 0 и 0.2, сетка M."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
LAM = float(os.environ.get('LAM', str(math.pi)))
def f(m):                                                                                          # ∫_{|p|<Λ} d⁴p/(2π)⁴ ln(p² + m²) = (1/8π²)∫_0^Λ p³ ln(p²+m²) dp — аналитически
    m2 = m * m; L2 = LAM * LAM
    return (1 / (16 * math.pi ** 2)) * ((L2 * L2 - m2 * m2) * np.log(L2 + m2) + m2 * m2 * np.log(np.maximum(m2, 1e-300)) - L2 * L2 / 2 + L2 * m2) / 2
for rho in [float(x) for x in os.environ.get('RHOS', '0,0.2').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6)
    Hs0 = {kk: (h0 - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])), gg) for kk, (h0, gg, _) in blk.items()}
    Ms = np.arange(float(os.environ.get('LO', '6.0')), float(os.environ.get('HI', '13.01')), float(os.environ.get('STEP', '0.1'))); V = []; Vl = []; gap = []
    for M in Ms:
        lam = np.concatenate([la.eigvalsh(0.5 * ((h - M * gg) + (h - M * gg).conj().T)) for h, gg in Hs0.values()]); a = np.abs(lam)
        V.append(-f(a).sum()); Vl.append(-f(a[a < 0.5]).sum() + f(np.full((a < 0.5).sum(), 0.5)).sum()); gap.append(a.min())
    V = np.array(V); Vl = np.array(Vl); gap = np.array(gap)
    dV = np.gradient(V, Ms); mins = [i for i in range(1, len(Ms) - 1) if V[i] < V[i-1] and V[i] < V[i+1]]
    # вычесть гладкую часть (квадратичный фит) — что остаётся от лёгких мод
    res = V - np.polyval(np.polyfit(Ms, V, 2), Ms); rmins = [i for i in range(1, len(Ms) - 1) if res[i] < res[i-1] and res[i] < res[i+1]]
    print('ρ = %.2f: V(M) от %.2f до %.2f; dV/dM: %s' % (rho, V.min(), V.max(), ' '.join('%.1f:%.1f' % (m, d) for m, d in zip(Ms[::5], dV[::5]))), flush=True)
    print('   локальные минимумы V: %s' % (', '.join('%.2f' % Ms[i] for i in mins) or 'нет (монотонна)'), flush=True)
    print('   остаток после гладкой части — минимумы: %s' % ', '.join('%.2f (%.3f; щель %.3f)' % (Ms[i], res[i], gap[i]) for i in rmins), flush=True)
    print('   вклад лёгких мод (|λ| < 0.5) по M: %s' % ' '.join('%.1f:%.3f' % (m, v) for m, v in zip(Ms[::3], Vl[::3])), flush=True)
    print('   щель по M: %s   %.0f с' % (' '.join('%.1f:%.3f' % (m, g) for m, g in zip(Ms[::3], gap[::3])), time.time() - T0), flush=True)
print('M-конденсат: готово   %.0f с' % (time.time() - T0))
