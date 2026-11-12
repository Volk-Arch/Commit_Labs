"""§448: дрожь счёта для Λ на чистом кристалле. Наблюдатель не знает своей тени ⇒ не знает, какое он из событий кристалла с той же видимой историей; разброс числа событий
в его причинном ромбе (Александров, собственное время T, буст η — общая система, не система кристалла) по сдвигам окна (= по всем наблюдателям кристалла) — это и есть дрожь ν = дисперсия/N.
Окно данных для Λ (§445): ν = 0.15–0.58. Проверяется и рост: дисперсия ∝ N (Пуассон, ν постоянна) или медленнее (подавлена — гиперравномерность квазикристалла).
Окружение: RHO (1), ETA (0.8), TS (10,20,30), NOBS (100)."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.world.core import crystal, r_for_density
RHO = float(os.environ.get('RHO', 1.0)); ETA = float(os.environ.get('ETA', 0.8)); TS = [float(x) for x in os.environ.get('TS', '10,20,30').split(',')]; NOBS = int(os.environ.get('NOBS', 100))
def jitter(T, eta, seed=1):
    """наблюдатель — событие в начале координат; «незнание своей тени» — случайный сдвиг центра окна (равномерно в шаре r: начало остаётся событием).
    Сдвиг окна в тени ⇔ перенос наблюдателя по всему бесконечному кристаллу — выборки независимы."""
    r = r_for_density(RHO, 4); dt, dx = T * math.cosh(eta), T * math.sinh(eta); rng = np.random.default_rng(seed); Ns = []
    lo = np.array([-dt, -dx, 0, 0]); hw = T / 2 * math.exp(eta) + 0.5
    box = [(-dt - 0.2, 0.2), (-dx - hw, hw), (-T / 2 - 0.5, T / 2 + 0.5), (-T / 2 - 0.5, T / 2 + 0.5)]
    for _ in range(NOBS):
        while True:
            sh = rng.uniform(-r, r, 4)
            if (sh ** 2).sum() < r * r: break
        X = crystal(box, r, shift=list(sh)); e = X - lo
        m = (X[:, 0] < 0) & (X[:, 0] ** 2 - (X[:, 1:] ** 2).sum(1) > 1e-12) & (e[:, 0] > 0) & (e[:, 0] ** 2 - (e[:, 1:] ** 2).sum(1) > 1e-12); Ns.append(m.sum())
    Ns = np.array(Ns, float); return Ns.mean(), Ns.std()
if __name__ == '__main__':
    out = []
    for T in TS:
        N, s = jitter(T, ETA); out.append((N, s)); print('T = %4.1f, η = %.1f: N = %7.1f ± %5.1f; ν = %.3f' % (T, ETA, N, s, s * s / N))
    k = math.log(out[-1][1] / out[0][1]) / math.log(out[-1][0] / out[0][0])
    print('рост разброса: σ ∝ N^%.2f (Пуассон — 0.50); ν при N = 10²⁴⁰ ~ %.0e' % (k, (out[-1][1] ** 2 / out[-1][0]) * (1e240 / out[-1][0]) ** (2 * k - 1)))
    print('дрожь кристалла: готово')
