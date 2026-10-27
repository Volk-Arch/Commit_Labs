"""Ступень 6 (журнал `track31-doc` §179): масса стенки M из окна, а не окном по M.
(а) Геометрия: спектр локальных масс Вильсона W по типам меток — щель между «ямками» (только 0 и ±τ) и «стеной» (одна ±1): M обязан лежать в ней.
(б) Устойчивость (правило, не сито): перекрытие D = 1 + Γ₇ sign H(M) определено и локально, только пока у H(M) есть щель; самая защищённая точка — M*, где g(M) = min|λ(H(M))| максимальна.
    Ландшафт g(M) на всём интервале щели, ρ = 0 и 0.2 (точно, по 64 секторам); нули g — нуль-точки (границы окон).
(в) Глобальные средние окна (проверка, риск нумерологии): средняя W с весом окна, медиана и т. п."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
g7 = G7[:d, :d].toarray(); Hc = H0.tocsr()
Wl = np.array([np.real(np.trace(g7 @ Hc[i*d:(i+1)*d, i*d:(i+1)*d].toarray())) / d for i in range(n)])
ws = sorted(set(np.round(Wl, 3)))
inside = Wl[Wl < 11]; wall = Wl[(Wl > 11) & (Wl < 15)]
print('(а) W: ямки до %.3f, стена от %.3f; щель [%.3f, %.3f]; середина %.3f, ср. геом. %.3f' % (inside.max(), wall.min(), inside.max(), wall.min(), (inside.max() + wall.min()) / 2, math.sqrt(inside.max() * wall.min())), flush=True)
wn = w / w.sum()
print('(в) средние окна: ⟨W⟩_w = %.3f, ⟨W⟩ = %.3f, медиана W = %.3f, ⟨W⟩ по ямкам+стене = %.3f' % (wn @ Wl, Wl.mean(), np.median(Wl), Wl[Wl < 15].mean()), flush=True)
for rho in [float(x) for x in os.environ.get('RHOS', '0,0.2').split(',')]:
    eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6)
    Hs0 = {kk: (h0 - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])), gg) for kk, (h0, gg, _) in blk.items()}
    Ms = np.arange(float(os.environ.get('LO', '9.6')), float(os.environ.get('HI', '12.65')), float(os.environ.get('STEP', '0.05')))
    gs = []
    for M in Ms:
        g = min(np.abs(la.eigvalsh(0.5 * ((h - M * gg) + (h - M * gg).conj().T))).min() for h, gg in Hs0.values()); gs.append(g)
    gs = np.array(gs); loc = [i for i in range(1, len(Ms) - 1) if gs[i] >= gs[i-1] and gs[i] >= gs[i+1]]
    print('(б) ρ = %.2f: g(M) = min|λ| — %s' % (rho, '  '.join('%.2f:%.3f' % (m, g) for m, g in zip(Ms, gs))), flush=True)
    print('     локальные максимумы щели: %s; глобальный — M* = %.2f (g = %.4f)   %.0f с' % (', '.join('%.2f (%.4f)' % (Ms[i], gs[i]) for i in loc), Ms[np.argmax(gs)], gs.max(), time.time() - T0), flush=True)
print('ступень 6: готово   %.0f с' % (time.time() - T0))
