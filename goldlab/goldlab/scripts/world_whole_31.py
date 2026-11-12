"""§414: мир целиком — от правила до масс одной цепочкой (итератор и окно, `goldlab.world.iterate`).
1. Правило → тонкие метки (самодуальный куб × шар тени) при ρ* = 0.24.
2. Итератор ×τ: поколения — пережившие k шагов назад; глубина «назад + вперёд»; неподвижная точка — центр окна.
3. Места поворота C(k) — встречи с поперечными нитями, глубокими в плоскости движения (мера круга в 4-шаре метки, §395).
4. Единица: молекулы горизонта 4D (0.127 на ā², §90) × метки как сорта (§400).
5. Показатель поворота n = 20·(1 + F): F — плоскости, не задетые формой связи (SO(10), §413), 20 — вес шага итератора по двум событиям.
6. Автомат масс с этим всем (зеркало верха, три обода, чтение на шаг ниже зерна — выборы, §355) против опыта."""
import os, sys, math, itertools, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); sys.path.insert(0, os.path.join(_D, '..', '..'))
from goldlab.world.iterate import thin_labels, depth, generations, step_weight, TAU
from unit_species_31 import unit
lt = math.log(TAU)
if __name__ == '__main__':
    Yw, Yp, r = thin_labels(0.24); a, b = depth(Yw, Yp, r); gens = generations(Yw, Yp, r)
    print('1–2. меток %d; поколения (пережившие k шагов назад) %s; глубина назад + вперёд: %s' % (len(Yw), gens, [int(((a >= i) & (b >= j)).sum()) for i, j in ((0, 1), (1, 0), (1, 1), (2, 0), (0, 2))]))
    fp = np.nonzero(np.all(np.abs(Yw) < 1e-12, 1))[0]; print('   неподвижная точка ×τ: метка %s (центр окна)' % fp.tolist())
    y2 = (Yp ** 2).sum(1); R2 = r * r; P1 = lambda u: 2 * u - u * u
    C = np.array([((a >= k) * P1(np.clip(R2 * TAU ** (-2 * k) / (R2 - y2), 0, 1))).sum() for k in range(3)])
    print('3. места поворота C(k) = %.1f, %.3f, %.4f — ступени τ^%.2f, τ^%.2f' % (*C, math.log(C[0] / C[1]) / lt, math.log(C[1] / C[2]) / lt))
    u = unit(0.24); MG = 1.22e19 / (u['a'] * 3.38); print('4. единица: ā₄/ℓ_P = %.2f ⇒ зерно %.2e ГэВ' % (u['a'], MG))
    import pairing_31 as PR
    M = PR.C @ PR.G[0]; F = {sum(x != y for x, y in zip(PR.bits[i], PR.bits[k])) for i in PR.S16 for k in PR.S16 if abs(M[i, k]) > 1e-9}
    w = step_weight(10) ** 2; n = [20 * (1 + f) for f in sorted(F)]
    print('5. форма связи 10 (одна ось): F = %s ⇒ n = %s; вес шага по двум событиям τ^%.0f' % (sorted(F), n, math.log(w) / lt))
    os.environ['MG'] = '%.4e' % MG
    import rules_31 as RU
    uq, d, e, d10 = RU.model('зеркало', 'три'); lread = math.log10(MG) - 20 * math.log10(TAU)
    rr, mean, spr, worst = RU.compare(lread, uq, d, e)
    print('6. автомат масс на этом зерне, чтение на шаг ниже зерна (10^%.2f): модель/опыт %s' % (lread, ' '.join('%s %.2f' % (nm, x) for nm, x in zip(RU.names, rr))))
    m3, m2, m1, D31, D21 = RU.neutrinos(uq, lread); print('   нейтрино: m₃ %.3f эВ, Δm²₂₁/Δm²₃₁ = %.4f (опыт 0.0295)' % (m3, D21 / D31))
    print('мир целиком: готово')
