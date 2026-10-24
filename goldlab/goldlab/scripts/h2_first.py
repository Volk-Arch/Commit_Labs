"""Диагноз вершины: первый порядок по отталкиванию электронов в H₂ (синглет σg²) — лестница при малой силе λ против ⟨σg σg| −(e²/2)|x₁ − x₂| |σg σg⟩
по непрерывным орбиталям Дирака того же R. Если недобор растёт с R — вершина теряет дальнюю часть взаимодействия."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, sys, math, numpy as np
os.environ.setdefault('LL', '24'); os.environ.setdefault('AT', '0.5'); os.environ['RS'] = '0'
src = open(_os.path.join(_HERE, 'h2_order.py'), encoding='utf-8').read().split("# атом H той же машиной")[0]; exec(src)
exec(open(_os.path.join(_HERE, 'h2_ci.py'), encoding='utf-8').read().split("EH = orbitals")[0].replace("e2 = float(os.environ.get('E2', '0.2'))", "e2 = 0.2"))
lam = float(os.environ.get('LAM', '0.1'))
for R in [float(v) for v in os.environ.get('RF', '1,2,4,6').split(',')]:
    Uf, Uev, F = field([-R / 2, R / 2], 0.2); K, pa, pb, (Eg, Eu) = one_body(Uf)
    xc, amp = Fe.crystal_orbitals(w, pa + pb, [Eg, Eu], ts + 1.5, L - 4); hg = hfun(xc, amp[0])
    E_, u_, v_ = orbitals(Fn * (np.abs(xg - R / 2) + np.abs(xg + R / 2)), 2); dg = np.abs(u_[:, 0]) ** 2 + np.abs(v_[:, 0]) ** 2; dg /= dg.sum()
    J = -(0.2 / 2) * (dg[:, None] * dg[None, :] * np.abs(xg[:, None] - xg[None, :])).sum()
    e2s = e2; e2 = 0.2 * lam
    e0 = pair_level(K, np.outer(fa, fa), hg, hg, 0, Eg, Uev, 2 * Eg, 0); e1 = pair_level(K, np.outer(fa, fa), hg, hg, 0, Eg, Uev, e0 + lam * J, 1); e2 = e2s
    print('R = %.1f: первый порядок — лестница %+.5f (на λ = %.2f), непрерывный J = %+.5f, отношение %.3f; σg кристалл %.4f, непр. %.4f' % (R, (e1 - e0) / lam, lam, J, (e1 - e0) / lam / J, Eg, E_[0]), flush=True)
