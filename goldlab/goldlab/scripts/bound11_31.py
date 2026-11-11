"""§359 (Н3): честный 1+1 — связанная пара двух массивных частиц на кристалле, без среднего поля.
Частицы — прогулка уголками (`qwalk_31`, §260): поворот с углом θ на глубоких событиях ({jτ} < p), масса m = θ·p. Пара — одна волна на парах мест ψ(x_A, x_B) (как `collide_31`, §334).
Притяжение — закон поля из порядка в 1+1 (`field11`): ½ за событие источника в прошлом конусе ⇒ линейный потенциал, V = κ·|x_A − x_B| (противоположные заряды).
Приближение (названо): поле мгновенное — запаздывание отброшено (для неподвижного источника в 1+1 закон точен). Среднего поля нет: пара запутана как угодно.
Проверки: (1) пара держится — разлёт ограничен, без притяжения — расползается; (2) уровни пары по автокорреляции ⟨ψ₀|ψ(t)⟩: разности E_n − E₁ против точной задачи
p²/(2μ) + κ|r| (μ = m/2; чётные — нули Ai′, нечётные — нули Ai, масштаб (κ²/2μ)^{1/3}); (3) однородная масса θ·p везде против кристалла."""
import os, time, numpy as np, scipy.sparse as sp
from scipy.special import ai_zeros
TAU = (1 + 5 ** .5) / 2; T0 = time.time()
L = int(os.environ.get('L', '256')); p = 0.3; th = float(os.environ.get('TH', '0.34')); m = th * p; kap = float(os.environ.get('KAP', '2e-4')); NT = int(os.environ.get('NT', '8192'))
j = np.arange(L)
def walk_op(theta):
    c, s = np.cos(theta), np.sin(theta); rows, cols, vals = [], [], []
    for x in range(L):
        xp, xm = (x + 1) % L, (x - 1) % L
        rows += [xp, xp, L + xm, L + xm]; cols += [x, L + x, x, L + x]; vals += [c[x], -1j * s[x], -1j * s[x], c[x]]
    return sp.csr_matrix((vals, (rows, cols)), shape=(2 * L, 2 * L))
def packet(x0, sig):
    env = np.exp(-(j - x0) ** 2 / (2 * sig ** 2)); psi = np.concatenate([env, env]) / np.sqrt(2); return psi / np.linalg.norm(psi)   # покой: спинор (1, 1)/√2
dx = np.abs(((j[:, None] - j[None, :]) + L // 2) % L - L // 2)                   # |x_A − x_B| по кругу
deep = ((j * TAU) % 1.0) < p
mu = m / 2; sc = (kap ** 2 / (2 * mu)) ** (1 / 3)
a, ap, _, _ = ai_zeros(5); lev = np.sort(np.concatenate([-ap, -a])) * sc                 # чётные: Ai′ = 0, нечётные: Ai = 0
print('m = θ·p = %.3f, κ = %.0e, L = %d; масштаб уровней (κ²/2μ)^⅓ = %.4f, размер пары (2μκ)^−⅓ = %.1f шага; точная задача: E_n − E₁ = %s'
      % (m, kap, L, sc, (2 * mu * kap) ** (-1 / 3), ', '.join('%.4f' % (x - lev[0]) for x in lev[1:5])), flush=True)
for nm, theta in (('однородно (θ·p везде)', np.full(L, m)), ('кристалл (θ на глубоких)', th * deep)):
    U = walk_op(theta); A = packet(L // 2, 15.0); B = packet(L // 2, 15.0); psi0 = np.outer(A, B)
    for g, lab in ((kap, 'с притяжением'), (0.0, 'без притяжения')):
        ph = np.exp(-1j * g * np.tile(np.tile(dx, (1, 2)), (2, 1))); psi = psi0.copy(); ac = np.zeros(NT, complex); sep = []
        for t in range(NT):
            ac[t] = np.vdot(psi0.ravel(), psi.ravel())
            if t % 512 == 0: P = (np.abs(psi) ** 2).reshape(2, L, 2, L).sum(axis=(0, 2)); sep.append(float((P * dx).sum()))
            psi = U @ (U @ psi.T).T; psi *= ph
        line = '%-26s %-15s разлёт ⟨|x_A − x_B|⟩ по времени: %s' % (nm, lab, ' '.join('%.1f' % x for x in sep))
        if g > 0:
            w = np.hanning(NT); F = np.abs(np.fft.fft(ac * w, 8 * NT)); E = -2 * np.pi * np.fft.fftfreq(8 * NT)
            from scipy.signal import find_peaks
            pk, _ = find_peaks(F, distance=32); pk = pk[(E[pk] > 2 * m - 0.02) & (E[pk] < 2 * m + 0.2)]; pk = pk[np.argsort(-F[pk])][:4]
            Eb = np.sort(E[pk] - 2 * m)
            line += ' | уровни пары E − 2m (четыре сильнейших пика): %s; точная задача (чётные, начальное состояние чётно по r): %s' % (', '.join('%.4f' % x for x in Eb), ', '.join('%.4f' % x for x in lev[[0, 2, 4, 6]]))
        print(line + '   %.0f с' % (time.time() - T0), flush=True)
print('связанная пара 1+1: готово')
