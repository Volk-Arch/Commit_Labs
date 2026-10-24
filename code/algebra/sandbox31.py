"""Песочница мира, первые сцены (журнал `track31-doc` §82): опыт = сцена (что и как положить в кусок мира) + приборы из списка (что считать).
Сцена А — «пролёт протона мимо готового водорода» (как Е2 §51, но собрана песочницей из каталога): населённости n = 2 после пролёта; эталон — сам опыт Е2 (`engine_coll31`), тот же
кусок мира и те же правила. Сцена Б — «дать миру жить»: готовый водород и второй протон рядом (R = 2.5 a₀), ничего не задаём — электрон сам перетекает к соседу и обратно
(резонансная перезарядка). Эталон тем же прибором: расщепление чётного и нечётного состояний H₂⁺ на той же решётке ΔE ⇒ период 2π/ΔE."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import sandbox as S, engine31 as E
from scipy.sparse.linalg import eigsh, LinearOperator
from scipy.optimize import curve_fit

if __name__ == '__main__':
    T0 = time.time(); N = 80; kap = 0.25; a0 = 4.0
    cat = S.catalog(); print('каталог предметов: %d (%s …); приборы: %s' % (len(cat), ', '.join(c['name'] for c in cat[:4]), ', '.join(S.INSTRUMENTS)), flush=True)
    if os.environ.get('SCENE', 'AB') in ('A', 'AB'):
        v = 2 * kap; b = 3 * a0; z0 = -(N / 2 - 3)
        spec = dict(world=dict(N=N, kap=kap), objects=[dict(kind='водород', pos=(0, 0, 0), state='1s'), dict(kind='протон', pos=(b, 0, z0), vel=(0, 0, v))],
                    run=dict(T=2 * abs(z0) / v, dt=0.25, every=10 ** 9), measure=['населённости уровней атома', 'норма'])
        sc, h = S.run_scenario(spec); pops = h[-1]['населённости уровней атома']; En2 = -0.125 * kap ** 2
        p1 = pops[0][1]; p2 = sum(p for e, p in pops if abs(e - En2) < 0.15 * abs(En2)); n2 = sum(1 for e, p in pops if abs(e - En2) < 0.15 * abs(En2))
        print('сцена А (песочница): водород 1s + протон на прямой b = 3a₀, v = 2v₀: P(1s) = %.4f, P(n = 2, уровни каталога) = %.5f (%d состояния; Е2 — 0.03181), норма %.6f   %.0f с'
              % (p1, p2, n2, h[-1]['норма'], time.time() - T0), flush=True)
    if os.environ.get('SCENE', 'AB') in ('B', 'AB'):
        R = 10; W = E.World(N, 1.0, kap); V = W.V_nucleus((0, 0, 0)) + W.V_nucleus((R, 0, 0)); Hf = W.H(V)
        w, U = eigsh(LinearOperator((N ** 3,) * 2, matvec=lambda x: Hf(x).real, dtype=float), k=2, which='SA', tol=1e-10); dE = abs(w[1] - w[0]); Tper = 2 * math.pi / dE
        print('эталон: H₂⁺ на той же решётке при R = %.1f a₀ — E_g = %.6f, E_u = %.6f, ΔE = %.6f ⇒ период перетекания %.0f (единицы ā/v, ħ = m = 1)   %.0f с' % (R / a0, w[0], w[1], dE, Tper, time.time() - T0), flush=True)
        spec = dict(world=dict(N=N, kap=kap), objects=[dict(kind='водород', pos=(0, 0, 0), state='1s'), dict(kind='протон', pos=(R, 0, 0))],
                    run=dict(T=1.25 * Tper, dt=0.25, every=40), measure=['заселённость у второго ядра'])
        sc, h = S.run_scenario(spec); t = np.array([x['t'] for x in h]); pB = np.array([x['заселённость у второго ядра'] for x in h])
        f = lambda t, A, om, c: c + A * np.sin(om * t / 2) ** 2
        p, _ = curve_fit(f, t, pB, p0=[pB.max() - pB.min(), dE, pB.min()]); Tfit = 2 * math.pi / p[1]
        print('сцена Б (мир живёт сам): электрон готового водорода перетекает ко второму протону: максимум у второго ядра %.3f при t = %.0f; подгонка c + A·sin²(ωt/2): A = %.3f, '
              'период %.0f против эталона 2π/ΔE = %.0f (%.3f)   %.0f с' % (pB.max(), t[np.argmax(pB)], p[0], Tfit, Tper, Tfit / Tper, time.time() - T0), flush=True)
