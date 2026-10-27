"""«Чистая ли нота?» (журнал `track31-doc` §183; мысль пользователя: одна нота, разложенная Фурье, — три). Фаза одного семейства (M = 8.43 — пик щели, и 11.0), вакуум «2 + 1» (ρ = 0.2),
плюс фон — рябь Хиггса на стене (профиль f₁ §174, C-нечётный скаляр φ(ℓ)·1, среднеквадратичная амплитуда A). Точный спектр по секторам (профиль симметричен к поворотам).
Считаем «лёгкие» состояния: (1) сингулярные числа перекрытия D = 1 + Γ₇ sign H (физические лёгкие — малые); (2) |λ| оператора H. Если фон делает из одной ноты аккорд — лёгких станет 3 × 8."""
import os, sys, math, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
exec(open(os.path.join(_D, 'vac3_31.py'), encoding='utf-8').read().split("E0, m0 = evalE")[0])
orb_of = np.empty(n, int)
for o, orb in enumerate(orbits): orb_of[np.array(orb)] = o
osz = np.array([len(o) for o in orbits]); Dh = 1 / np.sqrt(osz)
Pi = np.load(os.path.join(_D, '..', '..', 'work', 'ovhpi_r0.2_M11.466.npz'))['Pi']; lam, V = la.eigh(Dh[:, None] * Pi * Dh[None, :]); o_ = np.argsort(-lam)
f1 = (Dh * V[:, o_[0]])[orb_of]; f1 /= np.sqrt((f1 ** 2).mean())                               # среднеквадратичная 1 на метку
colorb = {}
for kk, B in Bs.items():
    Bc = B.tocsc(); colorb[kk] = np.array([orb_of[Bc.indices[Bc.indptr[q]] // d] for q in range(B.shape[1])])
fo = np.array([f1[orb[0]] for orb in orbits])
rho = 0.2; eps = 0.01 + rho * np.array([1, 1, -2]) / math.sqrt(6)
for Mo in [float(x) for x in os.environ.get('MS', '8.43,11.0').split(',')]:
    for A in [float(x) for x in os.environ.get('AS', '0,0.05,0.2,0.5').split(',')]:
        svs = []; evs = []
        for kk, (h0, gg, _) in blk.items():
            Hs = h0 - Mo * gg - sum(e_ * Pb for e_, Pb in zip(eps, blkP[kk])) + A * np.diag(fo[colorb[kk]]); Hs = (Hs + Hs.conj().T) / 2
            e, U = la.eigh(Hs); evs += list(np.abs(e)); svs += list(la.svdvals(np.eye(len(e)) + gg @ ((U * np.sign(e)) @ U.conj().T)))
        svs = np.sort(svs); evs = np.sort(evs)
        print('M = %.2f, A = %.2f: перекрытие — низшие сингулярные %s; число < 0.01: %d, < 0.05: %d, < 0.1: %d | H — низшие |λ| %s   %.0f с'
              % (Mo, A, ' '.join('%.3g' % x for x in svs[:28:3]), (svs < 0.01).sum(), (svs < 0.05).sum(), (svs < 0.1).sum(), ' '.join('%.3f' % x for x in evs[:6]), time.time() - T0), flush=True)
print('нота: готово   %.0f с' % (time.time() - T0))
