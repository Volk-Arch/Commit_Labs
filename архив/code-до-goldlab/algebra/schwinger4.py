"""Модель Швингера, шаг 4 (кристалл): аномалия СЧЁТОМ. Море = моды iΔ с λ < 0 (знак спектра SJ). В однородном поле E весь
поток Φ = E·(площадь ромба) по теореме об индексе перекачивает моды через нуль: число положительных мод меняется на Φ/2π
на каждую киральность (непрерывный эталон: заряд оси Q₅ = (e/π)∫E d²x на две киральности).
Это целое число — без нормировок и подгонки. Из него: плотность моря δn = −V/π и масса бозона² = e²/π (Кулон 1+1 точен).
Поле U(t, x) = −E·x (статический потенциал), фаза по уголку; вставка σF = i·side·U′/ρ — со вставкой и без."""
import sys, os, math, time, numpy as np
sys.path.insert(0, '/home/claude/goldlab')
from goldlab import worlds as Wd
from goldlab.causal import causal
from goldlab.propagate import corner_phase_general
rho = float(os.environ.get('RHO', '4')); LS = [float(s) for s in os.environ.get('LS', '8,10').split(',')]
ES = [float(s) for s in os.environ.get('ES', '0,0.02,0.05,0.1,0.15,0.2').split(',')]
T0 = time.time()
for L in LS:
    w = Wd.gold11(rho, L); t, x, n = w.t, w.x, w.n; C = causal(w.X); I, J = np.nonzero(C); A = 2 * L * L
    for side in (1, -1):
        for ins in (0.0, 1.0):
            line = []
            for E in ES:
                Uf = lambda tt, xx, E=E: -E * xx
                Phi = np.zeros((n, n), complex); Phi[I, J] = 0.5 * np.exp(1j * corner_phase_general(Uf, t[I], x[I], t[J], x[J], side))
                B = np.full(n, 1j * ins * side * (-E) / rho)
                K = np.linalg.solve((np.eye(n) - B[:, None] * Phi).T, Phi.T).T
                lam = np.linalg.eigvalsh(1j * (K - K.conj().T)); lc = math.sqrt(n) / (4 * math.pi)
                line.append('E=%.2f Φ/2π=%.2f: +%d −%d (|λ|>λc: +%d −%d)' % (E, E * A / (2 * math.pi), (lam > 0).sum(), (lam < 0).sum(), (lam > lc).sum(), (lam < -lc).sum()))
            print('L=%g n=%d сторона %+d вставка %g:\n   %s   %.0f с' % (L, n, side, ins, '\n   '.join(line), time.time() - T0), flush=True)
