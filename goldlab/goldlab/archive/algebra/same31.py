"""Трек 3+1, шаг 2а: ОДНО правило счёта в 1+1 и 3+1 (журнал `track31-doc` §3). Правило переноса: операции порядка не знают размерности.

Правило 1+1 — «вес на каждую сравнимую пару» (свет = счёт, с массой — J0(mτ) на паре) — переносится в 3+1 БЕЗ изменений: ни связей, ни
c = √ρ/(2π√6), ни формул 3+1. Размерность не задаётся, а читается из порядка:
  • d̂ — по доле сравнимых пар в ромбовом мире (Мирхейм–Мейер): r = Γ(d+1)Γ(d/2)/(2Γ(3d/2)); 1+1 → ½, 3+1 → 1/10;
  • интервал пары τ̂ — по счёту N = |{z: x ≺ z ≺ y}| = ρ·V_d(τ), V_d(τ) = 2ω_{d−1}(τ/2)^d/d (одна формула для любых d, d = d̂), ρ — счёт n/V_мира.
Тождество (проверено аналитически): Σ по сравнимым парам J0(mτ) = A_d·(□ + m²)^{−d/2}, A_d = 2^{d−1}π^{d/2−1}Γ(d/2) — в 1+1 это частица,
в 3+1 — частица «в квадрате» (тот же полюс ω² = k² + m², кратность d/2). Значит, счёт обязан дать оболочку массы в любой размерности,
а размерность видна только как кратность полюса α.
Прибор дисперсии (как disp11): ядро усредняется по парам с данным Δt и Фурье по Δx в направлении u:
  g_k(t) = Σ w·cos(k u·Δx)/(ρ·Δt_бин·N_ист);  непрерывная: g_k(t) = A·√π/Γ(α)·(t/2ω)^{α−½}·J_{α−½}(ωt).
  Время кристалла квантовано — гребёнка по Δt есть и у счёта в 1+1 (зубцы 0 / 4 / 0 / 4 …); подгонка по бинам несмещённа, а ровность по времени
  проверяется накопленным ∫₀^T g dt (динамика интегрирует гребёнку).
Подгонка (A, ω, α) свободно — α должна выйти d/2 сама; затем α = d̂/2 и (A, ω). Безмассовый случай — w = 1 на паре (ровно правило 1+1).
Чтение без бинов: комплексное преобразование Лапласа D(z) = Σ_пар w·cos(k u·Δx)·e^{−zΔt}/(ρN_ист), z = σ − iΩ (σ = 0.5, 0.8, 1.2; Ω = 0…5),
против того же интеграла от непрерывной g_k (с той же обрезкой окна Tmax)."""
import os as _os, sys as _sys
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import os, math, time, numpy as np
from scipy.special import jv, j0, j1, gamma
from scipy.optimize import least_squares, brentq
from goldlab import worlds as Wd
from goldlab.instruments31 import order_matrix, A_d, count_model as model, count_model_cum as model_cum, count_cum_ratio as cum_ratio, count_fit as fit, count_zgrid as zgrid, count_model_z as model_z, count_fit_z as fit_z, count_model_tail_z as model_tail_z, count_fit_tail as fit_tail, count_collect as collect, mm_dim_matrix as mm_dim   # приборы — goldlab/instruments31.py


TAU = (1 + 5 ** 0.5) / 2


def vol(d, tau):        # объём ромба с временной высотой τ в d измерениях
    w = math.pi ** ((d - 1) / 2) / gamma((d + 1) / 2); return 2 * w * (tau / 2) ** d / d


def run(dim, rho, h, Tmax, ms, ks, bw, nworld=1):
    dirs = ({'x': (1,)} if dim == 2 else
            ({'x': (1, 0, 0), '(1,1,1)': (1, 1, 1), '(1,τ,0)': (1, TAU, 0)} if os.environ.get('DIRS', '6') == '3' else
             {'x': (1, 0, 0), 'y': (0, 1, 0), 'z': (0, 0, 1), '(1,1,1)': (1, 1, 1), '(1,τ,0)': (1, TAU, 0), '(0,1,τ)': (0, 1, TAU)}))
    acc = {'nsrc': 0, 'npair': 0, 'bin': {}, 'z': {}}; rs = np.random.default_rng(1); ds = []; rhos = []; ns = []; z = zgrid()
    for wi in range(nworld):
        if dim == 2:
            X = (Wd.gold11(rho, h) if wi == 0 else Wd.gold11_shift(rho, h, tuple(rs.uniform(-0.5, 0.5, 2)))).X
        else:
            X = (Wd.poisson31(rho, H=2 * h, seed=11 + wi).X if os.environ.get('WORLD', 'gold') == 'poisson' else
                 Wd.gold31(rho, 'diamond', H=2 * h, shift=None if wi == 0 else tuple(rs.uniform(-0.5, 0.5, 4))).X)
        X = X[np.argsort(X[:, 0], kind='stable')]; C = order_matrix(X); d, rr = mm_dim(C)
        ds.append(d); rhos.append(len(X) / vol(d, 2 * h)); ns.append(len(X))       # ρ — счёт n/V_мира (нужен только для амплитуды A)
        acc = collect(X, C, h, d, Tmax, ms, dirs, ks, bw, z, acc); del C
    d = float(np.mean(ds)); rho_e = float(np.mean(rhos)); nb = int(round(Tmax / bw)); tb = (np.arange(nb) + 0.5) * bw
    outs = {}
    for m in ms:
        out = {'d': d, 'ds': ds, 'rho': rho_e, 'n': ns, 'nsrc': acc['nsrc'], 'npair': acc['npair'], 'rows': {}, 'cum': {}}
        for name in dirs:
            for k in ks:
                D = acc['z'][(m, name, k)] / (rho_e * acc['nsrc']); g = acc['bin'][(m, name, k)] / (rho_e * bw * acc['nsrc'])
                if os.environ.get('KERNEL', 'count') == 'tail':
                    pt, rt = fit_tail(z, D, k, m, Tmax); out['rows'][(name, k)] = (pt, rt); continue
                pf, rf = fit_z(z, D, k, m, Tmax); px, rx = fit_z(z, D, k, m, Tmax, al_fix=d / 2)
                out['rows'][(name, k)] = (pf, rf, px, rx); out['cum'][(name, k)] = cum_ratio(tb, g, px)
        outs[m] = out
    return outs

def report(tag, o, m, ks):
    Ad = A_d(o['d'])
    print('%s: миров %d, событий %s; d̂ из счёта = %s (среднее %.3f); ρ из счёта %.3f; источников %d, пар %d'
          % (tag, len(o['n']), o['n'], ' '.join('%.3f' % v for v in o['ds']), o['d'], o['rho'], o['nsrc'], o['npair']), flush=True)
    names = list(dict.fromkeys(k[0] for k in o['rows']))
    for name in names:
        s = []
        for k in ks:
            pf, rf, px, rx = o['rows'][(name, k)]; w0 = math.sqrt(k * k + m * m)
            s.append('k=%.1f: α %.2f, ω/ω₀ %.3f (невязка %.3f) | α=d̂/2: ω/ω₀ %.3f, A/A_d %.3f, невязка %.3f' % (k, pf[2], pf[1] / w0, rf, px[1] / w0, px[0] / Ad, rx))
        print('   %-8s ' % name + '\n            '.join(s), flush=True)
    cr = np.array(list(o['cum'].values()))
    print('   ровность по времени ((накопленное − кривая)/размах при T = ¼, ½, ¾, 1 окна; среднее по направлениям и k): %s' % ' '.join('%.3f ± %.3f' % (a, b) for a, b in zip(cr.mean(0), cr.std(0))), flush=True)
    vals = np.array([[o['rows'][(nm, k)][2][1] ** 2 - k * k for k in ks] for nm in names])
    al = np.array([[o['rows'][(nm, k)][0][2] for k in ks] for nm in names])
    print('   сводка: свободная кратность α = %.3f ± %.3f (d̂/2 = %.3f); ω² − k² = %.4f ± %.4f (m² = %.4f); разброс ω/ω₀ по направлениям при одном k: %s'
          % (al.mean(), al.std(), o['d'] / 2, vals.mean(), vals.std(), m * m,
             ' '.join('%.3f' % np.std([o['rows'][(nm, k)][2][1] / math.sqrt(k * k + m * m) for nm in names]) for k in ks)), flush=True)
    return al.mean(), vals.mean()


def diff_mass(O, m, ks, kmax=2.0):
    """разностное чтение массы: ω²(m) − ω²(0) на тех же парах и тем же k — гребёнка и зерно сокращаются."""
    r0, r1 = O[0.0]['rows'], O[m]['rows']; v = [r1[key][2][1] ** 2 - r0[key][2][1] ** 2 for key in r0 if key[1] <= kmax]
    return float(np.mean(v)), float(np.std(v))

if __name__ == '__main__':
    T0 = time.time(); part = os.environ.get('PART', 'all')
    if part == 'tail':
        ks = tuple(float(v) for v in os.environ.get('KS', '0.5,1.0,1.5,2.0').split(','))
        rho = float(os.environ.get('RHO', '2')); h = float(os.environ.get('HH', '7.5')); Tm = float(os.environ.get('TMAX', '4')); nw = int(os.environ.get('NW', '2'))
        MS = [float(v) for v in os.environ.get('MS', '0.3,0.45,0.6').split(',')]; O = run(4, rho, h, Tm, MS, ks, 0.1, nworld=nw)
        print('3+1, частица = счёт, просуммированный по массам ≥ m; хвост −2mJ1(mτ̂)/τ̂ на сравнимую пару (= 8π(G_m − G_0), конус сокращается): миров %d, событий %s, d̂ %.3f'
              % (len(O[MS[0]]['n']), O[MS[0]]['n'], O[MS[0]]['d']), flush=True)
        for m in MS:
            rows = O[m]['rows']; names = list(dict.fromkeys(q[0] for q in rows)); A8 = 8 * math.pi
            for name in names:
                print('   m = %.2f %-8s ' % (m, name) + '; '.join('k=%.1f: ω/ω₀ %.3f, невязка %.2f (у предсказания ω₀ без подгонки %.2f)' % (k, rows[(name, k)][0][1] / math.sqrt(k * k + m * m), rows[(name, k)][1], rows[(name, k)][0][2]) for k in ks), flush=True)
            v = np.array([rows[q][0][1] ** 2 - q[1] ** 2 for q in rows if q[1] >= 1.0])
            print('   m = %.2f: ω² − k² (k ≥ 1) = %.4f ± %.4f (m² = %.4f)   %.0f с' % (m, v.mean(), v.std(), m * m, time.time() - T0), flush=True)
    if part in ('all', '11'):
        ks = (0.5, 1.0, 1.5, 2.0)
        O = run(2, 4.0, 16.0, 8.0, (0.0, 0.5), ks, 0.2, nworld=2)
        for m in (0.0, 0.5):
            o = O[m]; report('1+1, m = %g (правило: %s на сравнимую пару)' % (m, '1' if m == 0 else 'J0(mτ̂)'), o, m, ks)
            print('   %.0f с' % (time.time() - T0), flush=True)
        a, b = diff_mass(O, 0.5, ks); print('1+1 разностная масса (k ≤ 2): ω²(m) − ω²(0) = %.4f ± %.4f (m² = %.4f)' % (a, b, 0.25), flush=True)
    if part in ('all', '31'):
        ks = tuple(float(v) for v in os.environ.get('KS', '1.0,1.5,2.0,2.5').split(','))
        rho = float(os.environ.get('RHO', '2')); h = float(os.environ.get('HH', '7')); Tm = float(os.environ.get('TMAX', '3.5')); nw = int(os.environ.get('NW', '2'))
        MS = [float(v) for v in os.environ.get('MS', '0,0.4').split(',')]; O = run(4, rho, h, Tm, MS, ks, 0.1, nworld=nw)
        for m in MS:
            o = O[m]; report('3+1, m = %g (то же правило: %s на сравнимую пару)' % (m, '1' if m == 0 else 'J0(mτ̂)'), o, m, ks)
            print('   %.0f с' % (time.time() - T0), flush=True)
        for m in MS:
            if m > 0 and 0.0 in O: a, b = diff_mass(O, m, ks); print('3+1 разностная масса (k ≤ 2): ω²(m) − ω²(0) = %.4f ± %.4f (m² = %.4f)' % (a, b, m * m), flush=True)
