"""МАССЫ С КРИСТАЛЛА целиком (instruments/masses.py, thin_families.py, spinor10.py) — замена fam3_31, masses11_31, rules_31, unit_species_31, pairing_31, world_whole_31.
Печатает цепочку по звеньям: метки и поколения → места поворота C(k) → единица → алгебра формы связи и порядок → текстура ободов → показатель поворота → автомат канона и выборы → нейтрино → щели для симулятора."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world.core import crystal, precedes, r_for_density
from goldlab.world.iterate import thin_labels, depth, generations, TAU
from goldlab.instruments import masses as M, thin_families as TF, spinor10 as S10
lt = math.log(TAU)
Yw, Yp, r = thin_labels(0.24); a, b = depth(Yw, Yp, r); gens = generations(Yw, Yp, r)
print('1. меток %d; поколения (пережившие k шагов назад) %s; неподвижная точка ×τ — метка %s (центр окна)' % (len(Yw), gens, np.nonzero(np.all(np.abs(Yw) < 1e-12, 1))[0].tolist()))
C = M.C; print('2. места поворота C(k) = %.1f, %.3f, %.4f — ступени ×%.2f ×%.2f (τ^%.2f, τ^%.2f)' % (*C, C[0] / C[1], C[1] / C[2], math.log(C[0] / C[1]) / lt, math.log(C[1] / C[2]) / lt))
print('3. единица — молекулы горизонта n = %.4f ± %.4f на ā² (§468), каждая метка — свой вид:' % (M.N_MOL, M.DN_MOL))
for rho in (0.2, 0.24, 0.3):
    u = M.unit(rho); print('   ρ = %.2f: меток %d, ā₄/ℓ_P = %.2f ± %.2f; зерно %.3e ГэВ' % (rho, u['labels'], u['a'], u['da'], 1.22e19 / (u['a'] * 3.38)))
print('4. форма связи (чистые спиноры событий): ' + '; '.join('r = %d — F = %s' % (q, S10.F_of_form(q)) for q in (1, 3, 5)))
X = crystal([(0, 3)] + [(-2, 2)] * 3, r_for_density(1.0, 4)); Cr = precedes(X)
for nm, Sv in (('всё ×τ', np.full(4, TAU)), ('плоскость (t, x¹) ×τ', np.array([TAU, TAU, 1, 1])), ('плоскость (x², x³) ×τ', np.array([1, 1, TAU, TAU])), ('ось x¹ ×τ', np.array([1, TAU, 1, 1]))):
    print('   порядок: %-22s «раньше» изменилось у доли пар %.3f' % (nm, (precedes(X * Sv) != Cr).sum() / Cr.sum()))
G = TF.G; print('5. текстура: перекрытия семейств G: 5917–245 %.4f, 245–13 %.4f; вес обода мира 13 %.8f (48/49 = %.8f)' % (G[0, 1], G[1, 2], TF.RB[2, 2], 48 / 49))
for nm, sg, mode in (('диагональ, два обода (§316)', (0, 1, -1), 'naive'), ('Шур, три обода', (-1, 1, -1), 'schur')):
    fd, fl = TF.Ftex(-.5, sg, mode), TF.Ftex(1.5, sg, mode)
    print('   %-28s F низ %s | F лептон %s | лептон/низ %s | (F_μ/F_e)/(F_s/F_d) = %.2f (опыт 10.61 ± 0.2)' % (nm + ':', ' '.join('%.4f' % x for x in fd), ' '.join('%.4f' % x for x in fl), ' '.join('%.4f' % x for x in fl / fd), (fl[1] / fl[2]) / (fd[1] / fd[2])))
print('6. показатель поворота n = 20(1 + a) + 10F + (4 − 2a)f (третье / второе / первое поколение): ' + '; '.join('%s %s' % (nm, [M.ladder(F, f, q) for q in range(3)]) for nm, F, f in (('ν^cν^c', 0, 0), ('верх', 4, 4), ('низ и лептон', 4, 6))))
print('7. автомат (зерно %.3e ГэВ из единицы; первое поколение τ⁻%d от зерна):' % (M.MG, M.N_FIRST))
for nm, kw in (('канон: зеркало + три обода', dict(up='зеркало', rims='три')), ('зеркало, два обода', dict(up='зеркало', rims='два')), ('зеркало, без части 15', dict(up='зеркало', rims='нет'))):
    uq, d, e, _ = M.model(**kw)
    for lab, lm in (('на зерне', M.lgMG), ('на ступень ниже зерна', M.LREAD)):
        rr, mean, spr, worst = M.compare(lm, uq, d, e)
        print('   %-28s %-22s модель/опыт %s | среднее ×%.3f, разброс ×%.3f, худшее ×%.3f' % (nm, lab, ' '.join('%s %.2f' % (q, x) for q, x in zip(M.names, rr)), mean, spr, worst))
s0 = M.spectrum(lepton_orbit=False); s = M.spectrum()
print('8. лептонный сектор — зерно своей орбиты 2 + 6 (λ_L = %.3f): модель/опыт %s | среднее ×%.3f, разброс ×%.3f, худшее ×%.3f' % (M.LAMBDA_L, ' '.join('%s %.2f' % kv for kv in s['ratio'].items()), s['mean'], s['spread'], s['worst']))
for lab, q in (('одно зерно (без орбит)', s0), ('зерно своей орбиты', s)):
    print('   нейтрино, %s: m₃ %.4f эВ (опыт 0.0501), m₂ %.5f, m₁ %.6f; Δm²₂₁/Δm²₃₁ = %.4f (опыт 0.0295)' % (lab, q['masses']['ν3'], q['masses']['ν2'], q['masses']['ν1'], q['dm21'] / q['dm31']))
g = M.gaps_for(['t', 'b', 'τ', 'c', 'μ']); print('9. щели для симулятора (тяжёлому 0.3): ' + ', '.join('%s %.4f' % kv for kv in g.items()))
print('массы с кристалла: готово')
