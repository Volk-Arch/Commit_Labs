"""κ = 0: масса без остановок (dirac-doc §68). Кварк вовсе без голой массы (m = 0, ни одной остановки) на срезе из порядка; одетый вакуум (уравнение щели)
сам даёт кварку массу — «конституентную»: киральный угол моря φ(k) ≠ ±π/2 при малых k, M(k) = k·ctg φ(k). Спектр мезонов задаётся одной связью g:
пион 0 (голдстоун), дальше скалярный и псевдоскалярные — сверка с эталоном Барса — Грина при m = 0 (2.392g, 3.711g, 4.738g).
Чтение: толчок скаляром ψ̄ψ (возбуждает скалярные) и псевдоскаляром (пион и возбуждённые псевдоскалярные)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
os.environ.setdefault('H0V', 'four'); os.environ.setdefault('VX', 'count')
from goldlab.physics import gap11 as G
from goldlab.instruments import slice11 as S

def chiral_angle(Pi, n, a):
    """киральный угол моря в середине среза: строка Π из центра → Фурье по счёту; компоненты «импульс»/«масса» → φ(k)."""
    c = n // 2; w = np.hanning(n // 2); sl = slice(c - n // 4, c - n // 4 + n // 2); j = np.arange(n // 2) - n // 4
    rowp = Pi[c, sl] * w; rowm = Pi[c, n + c - n // 4: n + c - n // 4 + n // 2] * w        # блок R–R («импульс») и R–L («масса»)
    ks = np.linspace(0.05, 2.5, 50); F = np.exp(1j * np.outer(ks, j * a))
    pk = np.abs(F @ rowp); mk = np.abs(F @ rowm)
    return ks, np.arctan2(np.abs(pk), np.abs(mk))

if __name__ == '__main__':
    T0 = time.time(); xc, xt, I = S.build(4.0, float(os.environ.get('LL', '22')), float(os.environ.get('SC', '0.29'))); n = len(xc); a = xc[1] - xc[0]
    print('срез из порядка: %d событий, шаг %.3f; кварк без голой массы (m = 0, κ = 0)' % (n, a), flush=True)
    o = G.run_order(xc, 0.0, rpa_ok=False, coord='count'); print('конденсат %+.4f (−0.408); щель сошлась %.0e' % (o['cond'], o['res']), flush=True)
    D = G.vlin_dof(np.r_[xc, xc], xc); H0 = G.h0_fourier(xc, 0.0); Pi0, _ = G.sign_h(G.h0_fourier(xc, 0.6)); Pi, H, e, res, k = G.gap_h(H0, D, math.pi, Pi0)
    ks, phi = chiral_angle(Pi, n, a); Mk = ks / np.tan(phi)
    print('динамическая масса кварка M(k) = k·ctg φ (единицы γ): k = %s → M = %s (эталон Барса — Грина при малых k ≈ 0.72–0.74)'
          % (' '.join('%.2f' % v for v in ks[[1, 3, 5, 8]]), ' '.join('%.3f' % v for v in Mk[[1, 3, 5, 8]])), flush=True)
    for kick in ('s', 'ps'):
        o = G.run_order(xc, 0.0, rpa_ok=False, td=True, T=float(os.environ.get('TT', '80')), coord='count', kick=kick)
        print('толчок %s: частоты отклика /g = %s   %.0f с' % ({'s': 'скаляр ψ̄ψ', 'ps': 'псевдоскаляр'}[kick], ' '.join('%.3f(%.2f)' % z for z in o['td']), time.time() - T0), flush=True)
