"""Ковариантность лёгких кварков на срезе (dirac-doc §67). Равновременная постановка выбирает систему отсчёта; физика от выбора зависеть не должна:
  (а) движущийся мезон: толчок с импульсом P (стоячая волна ±P под гауссом), частота отклика E(P) — чтение во времени оказалось смещённым (см. §67), канон — (в);
  (в) закон дисперсии мезонов прямо из RPA: у каждой моды частота ω и импульс k её переходной плотности; обязано ω² − k² = M² для всех мод;
  (б) срез в бустованной системе самого кристалла: антицепь вдоль линии t' = 0, t' = (e^{−η}u + e^{η}v)/2 (u, v — координаты из порядка, §57),
      η = ln τ (скорость 0.447); на нём — та же машина (кварк по счёту, вакуум порядка). Обязаны совпасть конденсат и масса мезона.
Всё из порядка: срез — slice_order.build, кварк — gap_chain.h0_fourier."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
os.environ.setdefault('H0V', 'four'); os.environ.setdefault('VX', 'count')
from goldlab.physics import gap11 as G
from goldlab.instruments import slice11 as S
TAU = (1 + 5 ** 0.5) / 2

if __name__ == '__main__':
    T0 = time.time(); mg = float(os.environ.get('MG', '0.5')); TT = float(os.environ.get('TT', '80')); Mg = math.sqrt(2) * mg
    if os.environ.get('PART', 'ab') .find('a') >= 0:
        xc, xt, I = S.build(4.0, float(os.environ.get('LLA', '22')), float(os.environ.get('SCA', '0.46')))
        print('(а) срез %d событий, длина %.1f, шаг %.3f' % (I['n'], xc[-1], xc[1] - xc[0]), flush=True)
        for P in [float(v) for v in os.environ.get('PS', '0,0.6,1.2').split(',')]:
            o = G.run_order(xc, mg, rpa_ok=False, td=True, T=TT, coord='count', P=P); E = o['td'][0][0] * math.sqrt(2)
            print('   P = %.2f (единицы γ): E = %.4f; √(E² − P²)/g = %.4f   %.0f с' % (P, E, math.sqrt(max(E * E - P * P, 0)) / math.sqrt(2), time.time() - T0), flush=True)
    if os.environ.get('PART', 'ab').find('b') >= 0:
        for eta in [float(v) for v in os.environ.get('ETAS', '0,%g' % math.log(TAU)).split(',')]:
            xc, xt, I = S.build(4.0, float(os.environ.get('LLB', '22')), float(os.environ.get('SCB', '0.29')), eta)
            o0 = G.run_order(xc, 0.0, rpa_ok=False, coord='count'); o = G.run_order(xc, mg, rpa_ok=False, td=True, T=TT, coord='count')
            print('(б) η = %.3f (скорость %.3f): срез %d событий, разброс t\' %.3f, расстояния %.3f…%.3f, ранг монотонен %.3f, шаг счётом %.3f; конденсат m = 0 %+.4f; '
                  'мезон m/g = %.2f: %.4f   %.0f с' % (eta, math.tanh(eta), I['n'], I['tspread'], I['dmin'], I['dmax'], I['mono'], xc[1] - xc[0], o0['cond'], mg, o['td'][0][0], time.time() - T0), flush=True)

    if os.environ.get('PART', 'ab').find('c') >= 0:
        xc, xt, I = S.build(4.0, float(os.environ.get('LLC', '14')), float(os.environ.get('SCC', '0.46'))); m = math.sqrt(2) * mg
        H0 = G.h0_fourier(xc, m); D = G.vlin_dof(np.r_[xc, xc], xc); Pi0, _ = G.sign_h(G.h0_fourier(xc, m + 0.6)); Pi, H, e, res, k = G.gap_h(H0, D, math.pi, Pi0)
        out = G.rpa_dispersion(H0, D, math.pi, Pi, xc, nmodes=int(os.environ.get('NMODES', '10')))
        inv = np.array([math.sqrt(max(w * w - kk * kk, 0)) / math.sqrt(2) for w, kk in out])
        for (w, kk), v in zip(out, inv): print('(в) ω = %.4f, k = %.3f: √(ω² − k²)/g = %.4f' % (w, kk, v), flush=True)
        print('(в) инвариантная масса по %d модам (k до %.2f): среднее %.4f, разброс %.4f (%.2f %%)   %.0f с' % (len(inv), max(kk for w, kk in out), inv.mean(), inv.std(), 100 * inv.std() / inv.mean(), time.time() - T0), flush=True)
