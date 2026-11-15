"""Пропагатор на чистом порядке в 3+1 (world.propagator; журнал track31-doc §3–§4, §495): частица — вес на сравнимую пару, интервал — счётом. Мир — кристалл-ромб
(окно тени — 4-шар, как он есть; без нитей и без среза). Читается закон ω(k) прибором дисперсии (instruments.dispersion) по шести направлениям.
  ЧАСТЬ tail: хвост −2mJ1(mτ̂)/τ̂ = 8π(G_m − G_0) — частица 3+1 без связей: ω/ω₀ по направлениям, ω² − k² против m².
  ЧАСТЬ count: «J0(mτ̂) на пару» (= (□ + m²)^{−d/2}) — свободная кратность полюса α (ожидание d̂/2 = 2) и ω² − k².
Запуск: PART=tail|count python propagator31.py   (RHO, HH — полувысота ромба, TMAX, NW — число миров (сдвиги окна), KS, MS)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from scipy.special import gamma
from goldlab.world import regions as Wd
from goldlab.world.order import causal
from goldlab.world.propagator import mm_dim, A_d
from goldlab.instruments.dispersion import zgrid, collect, fit_tail, fit_z
TAU = (1 + 5 ** .5) / 2
DIRS = {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1), '(1,1,1)': (1, 1, 1), '(1,τ,0)': (1, TAU, 0), '(0,1,τ)': (0, 1, TAU)}
def vol(d, tau): w = math.pi ** ((d - 1) / 2) / gamma((d + 1) / 2); return 2 * w * (tau / 2) ** d / d
def run(rho, h, Tmax, ms, ks, nw, kind):
    acc = None; rs = np.random.default_rng(1); ds, rhos, ns = [], [], []; z = zgrid()
    for wi in range(nw):
        X = Wd.gold31(rho, 'diamond', H=2 * h, shift=None if wi == 0 else tuple(rs.uniform(-0.5, 0.5, 4))).X
        X = X[np.argsort(X[:, 0], kind='stable')]; C = causal(X); d, _ = mm_dim(C); ds.append(d); rhos.append(len(X) / vol(4, 2 * h)); ns.append(len(X))       # d̂ — только проверка; в счёт идёт d = 4 (§523)
        acc = collect(X, C, h, d, Tmax, ms, DIRS, ks, z, kind, acc); del C
    d = float(np.mean(ds)); rho_e = float(np.mean(rhos)); out = {}
    for m in ms:
        for name in DIRS:
            for k in ks:
                D = acc['z'][(m, name, k)] / (rho_e * acc['nsrc'])
                out[(m, name, k)] = fit_tail(z, D, k, m, Tmax) if kind == 'tail' else (fit_z(z, D, k, m, Tmax), fit_z(z, D, k, m, Tmax, al_fix=2.0))
    return out, d, ns, acc
if __name__ == '__main__':
    T0 = time.time(); part = os.environ.get('PART', 'tail'); rho = float(os.environ.get('RHO', '2')); nw = int(os.environ.get('NW', '2'))
    if part == 'tail':
        h = float(os.environ.get('HH', '7.5')); Tm = float(os.environ.get('TMAX', '4')); ks = [float(v) for v in os.environ.get('KS', '0.5,1.0,1.5,2.0').split(',')]; ms = [float(v) for v in os.environ.get('MS', '0.3,0.45,0.6').split(',')]
        O, d, ns, acc = run(rho, h, Tm, ms, ks, nw, 'tail')
        print('3+1, хвост −2mJ1(mτ̂)/τ̂ на сравнимую пару: миров %d, событий %s, d̂ = %.3f, источников %d, пар %d' % (nw, ns, d, acc['nsrc'], acc['npair']), flush=True)
        for m in ms:
            for name in DIRS:
                print('   m = %.2f %-8s ' % (m, name) + '; '.join('k=%.1f: ω/ω₀ %.3f' % (k, O[(m, name, k)][0] / math.hypot(k, m)) for k in ks), flush=True)
            v = np.array([O[(m, nm, k)][0] ** 2 - k * k for nm in DIRS for k in ks if k >= 1.0]); sp = [np.std([O[(m, nm, k)][0] / math.hypot(k, m) for nm in DIRS]) for k in ks]
            print('   m = %.2f: ω² − k² (k ≥ 1) = %.4f ± %.4f (m² = %.4f); разброс ω/ω₀ по направлениям: %s   %.0f с' % (m, v.mean(), v.std(), m * m, ' '.join('%.3f' % s for s in sp), time.time() - T0), flush=True)
    else:
        h = float(os.environ.get('HH', '7')); Tm = float(os.environ.get('TMAX', '3.5')); ks = [float(v) for v in os.environ.get('KS', '1.0,1.5,2.0,2.5').split(',')]; ms = [float(v) for v in os.environ.get('MS', '0,0.4').split(',')]
        O, d, ns, acc = run(rho, h, Tm, ms, ks, nw, 'count')
        print('3+1, «J0(mτ̂) на сравнимую пару»: миров %d, событий %s, d̂ = %.3f' % (nw, ns, d), flush=True)
        for m in ms:
            al = np.array([O[(m, nm, k)][0][0][2] for nm in DIRS for k in ks]); w = np.array([[O[(m, nm, k)][1][0][1] for k in ks] for nm in DIRS])
            v = (w ** 2 - np.array(ks)[None, :] ** 2)
            print('   m = %.2f: свободная кратность α = %.3f ± %.3f (d̂/2 = %.3f); ω² − k² = %.4f ± %.4f (m² = %.4f); разброс ω по направлениям: %s   %.0f с'
                  % (m, al.mean(), al.std(), d / 2, v.mean(), v.std(), m * m, ' '.join('%.3f' % s for s in (w / np.hypot(np.array(ks), m)[None, :]).std(0)), time.time() - T0), flush=True)
