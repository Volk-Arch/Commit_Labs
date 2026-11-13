"""§448: дрожь счёта для Λ на чистом кристалле. Наблюдатель не знает своей тени ⇒ не знает, какое он из событий кристалла с той же видимой историей; разброс числа событий
в его причинном ромбе (Александров, собственное время T, буст η — общая система, не система кристалла) по сдвигам окна (= по всем наблюдателям кристалла) — это и есть дрожь ν = дисперсия/N.
Окно данных для Λ (§445): ν = 0.15–0.58. Проверяется и рост: дисперсия ∝ N (Пуассон, ν постоянна) или медленнее (подавлена — гиперравномерность квазикристалла).
Окружение: RHO (1), ETA (0.8), TS (10,20,30), NOBS (100)."""
import os, sys, math, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.instruments.jitter import count_jitter
RHO = float(os.environ.get('RHO', 1.0)); ETA = float(os.environ.get('ETA', 0.8)); TS = [float(x) for x in os.environ.get('TS', '10,20,30').split(',')]; NOBS = int(os.environ.get('NOBS', 100))
if __name__ == '__main__':
    out = []
    for T in TS:
        N, s = count_jitter(T, ETA, RHO, NOBS); out.append((N, s)); print('T = %4.1f, η = %.1f: N = %7.1f ± %5.1f; ν = %.3f' % (T, ETA, N, s, s * s / N))
    k = math.log(out[-1][1] / out[0][1]) / math.log(out[-1][0] / out[0][0])
    print('рост разброса: σ ∝ N^%.2f (Пуассон — 0.50); ν при N = 10²⁴⁰ ~ %.0e' % (k, (out[-1][1] ** 2 / out[-1][0]) * (1e240 / out[-1][0]) ** (2 * k - 1)))
    print('дрожь кристалла: готово')
