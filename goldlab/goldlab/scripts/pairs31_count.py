"""РОЖДЕНИЕ ПАР В 3+1 СЧЁТОМ ПО ПАРАМ (журнал track31-doc §591; к §509, §520, план II.5). Без моря, без среза, без конуса.
Пара — вершина: событие забирает квант источника и выпускает две ноги (§509). Две ноги массы m вместе — то же, что одна нога массы M ≥ 2m, взвешенная фазовым объёмом пары
(сумма двух пропагаторов по всем способам поделить импульс): N_пар = ∫_{2m} dM·2M·ρ₂(M)·N₁(M), ρ₂(M) = √(1 − 4m²/M²)/(16π²). Одна нога массы M — тот же счёт, что излучение (emit31,
`instruments.emission`): хвосты пропагатора на сравнимых парах, интервал — числом событий между; тяжёлые выше частот источника сокращают конус (ответ от их выбора не зависит).
Источник j(x) = e^{−r²/2σ²}·e^{−t²/2T²}·e^{−iωt} — «атом», колеблющийся T/(2π/ω) периодов. Сверка — та же формула в непрерывном пространстве.
Проверка: (1) N₁(M) счётом / непрерывно при M от 0 до выше частоты; (2) пары выше порога (ω > 2m) — то же отношение; ниже порога — только спектральный хвост источника, как в непрерывном.
Запуск: python pairs31_count.py [ρ] [число миров]; окружение: T (длительность источника), OM (частота), COMBOS ('1.2,2.4;1.5,3.0' — тяжёлые)."""
import os, sys, math, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from goldlab.world.regions import points_in_box31, r_for_density31
from goldlab.world.core import precedes
from goldlab.world.stream import tau_hat
from goldlab.instruments import emission as Em

SIG, T, OM, CUT = 1.0, float(os.environ.get('T', 2.5)), float(os.environ.get('OM', 0.6)), 2.8
COMBOS = tuple(tuple(float(v) for v in c.split(',')) for c in os.environ.get('COMBOS', '1.2,2.4;1.5,3.0;2.0,4.0').split(';'))

def cont(M):
    """непрерывное N₁(M): ∫ d³k/((2π)³2E)·|j̃(E, k)|², E = √(k² + M²)."""
    k = np.linspace(1e-6, 8 / SIG + 8, 200001); E = np.sqrt(k * k + M * M)
    return float(np.trapezoid(4 * math.pi * k * k / ((2 * math.pi) ** 3 * 2 * E) * (2 * math.pi) ** 3 * SIG ** 6 * np.exp(-k * k * SIG ** 2) * 2 * math.pi * T * T * np.exp(-(E - OM) ** 2 * T * T), k))

def world(rho0, w):
    ts, xs = CUT * T, CUT * SIG; box = [(-ts - xs, ts + xs)] * 4
    X = points_in_box31(box, r_for_density31(rho0), np.random.default_rng(50 + w).uniform(-0.5, 0.5, 4)); rho = len(X) / (2 * (ts + xs)) ** 4
    rr = np.linalg.norm(X[:, 1:], axis=1); X = X[(np.abs(X[:, 0]) < ts) & (rr < xs + ts - np.abs(X[:, 0]) + 0.01)]
    jv = np.exp(-(X[:, 1:] ** 2).sum(1) / (2 * SIG * SIG) - X[:, 0] ** 2 / (2 * T * T) - 1j * OM * X[:, 0])
    S = np.nonzero((np.abs(X[:, 0]) < ts) & (np.linalg.norm(X[:, 1:], axis=1) < xs))[0]
    XS = X[S]; C = precedes(XS); ii, jj = np.nonzero(C); Nm = Em.between(XS, X)
    tau_c = tau_hat(Nm[ii, jj], rho, 4)
    js = jv[S]; im = np.imag(np.conj(js[jj]) * js[ii]); return tau_c, im, rho, len(ii)

def one_leg(tau_c, im, rho, M):
    return np.mean([2 * (Em.weight(tau_c, M, Em.heavy_pair(*c)) * im).sum() / rho ** 2 for c in COMBOS])

def run(rho0=2.0, nw=2, Ms=None):
    Ms = np.linspace(0.0, 1.2, 25) if Ms is None else Ms; Wd = [world(rho0, w) for w in range(nw)]
    N1 = np.array([[one_leg(tc, im, rho, M) for M in Ms] for tc, im, rho, _ in Wd]).mean(0); Nc = np.array([cont(M) for M in Ms])
    return Ms, N1, Nc, sum(x[3] for x in Wd) // nw

def pairs(Ms, N, m):
    """N_пар = ∫ dM·2M·ρ₂(M)·N₁(M) по сетке M ≥ 2m (трапеции)."""
    rho2 = np.where(Ms > 2 * m, np.sqrt(np.clip(1 - 4 * m * m / np.maximum(Ms, 1e-9) ** 2, 0, 1)) / (16 * math.pi ** 2), 0.0)
    return float(np.trapezoid(2 * Ms * rho2 * N, Ms))

if __name__ == '__main__':
    rho0 = float(sys.argv[1]) if len(sys.argv) > 1 else 2.0; nw = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    t0 = time.time(); Ms, N1, Nc, npair = run(rho0, nw)
    print('одна нога массы M (ω = %.1f, T = %.1f — %.1f периода): пар событий в опоре %d' % (OM, T, T * OM / (2 * math.pi) * 2, npair))
    for M, a, b in zip(Ms[::3], N1[::3], Nc[::3]): print('  M = %.2f: счёт %.4e, непрерывно %.4e, отношение %s' % (M, a, b, '%.3f' % (a / b) if b > 1e-4 * Nc.max() else '(хвост)'))
    for m in (0.05, 0.15, 0.25, 0.35, 0.5):
        pc, pn = pairs(Ms, N1, m), pairs(Ms, Nc, m)
        print('  пары массы m = %.2f (порог 2m = %.2f %s ω): счёт %.3e, непрерывно %.3e, отношение %.3f' % (m, 2 * m, '<' if 2 * m < OM else '>', pc, pn, pc / pn if pn > 0 else float('nan')))
    print('%.0f с' % (time.time() - t0))
