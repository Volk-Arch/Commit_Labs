"""М2 (журнал `track31-doc` §231): одно поле с одним правилом остановок — сколько семейств? Остановки на всех глубоких событиях сразу: вес события растёт с глубиной его тени
(вложенные шары r_k), местная масса метки m(ℓ) = Σ_k (r_k² − |y′_ℓ|²)₊ (правило фермиона §211 по всем слоям) — и для сравнения остановки только на одном слое. Масса — в канале
спаривания (Намбу, частица–частица, U с ε = +1, `nambu_31`) с амплитудой a на тонком операторе порядка всего мира, 64 сектора. Если одно поле при каком-то a держит несколько низких октетов
(связанные состояния на глубоких слоях ниже щели башни 0.38), поколения могут быть одним полем; если всегда один — поколениям нужны отдельные поля, а окно задаёт лишь «ёмкость» (§226–229).
Печать: число уровней BdG ниже 0.3 (на сектор-пару, суммарно) и нижние уровни."""
import os, sys, time, itertools, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
src = open(os.path.join(_D, 'nambu_31.py'), encoding='utf-8').read(); src = src[:src.index("ab = np.abs(Y)")]
g = {'__file__': os.path.join(_D, 'nambu_31.py'), '__name__': 'nb'}; exec(compile(src, 'nambu_31.py', 'exec'), g)
Bs, hb, keys, Bc, partner, Umat, n, d, y2 = g['Bs'], g['hb'], g['keys'], g['Bc'], g['partner'], g['Umat'], g['n'], g['d'], g['y2']; r = g['g']['r']
TAU = (1 + 5 ** 0.5) / 2
U = Umat(1); Dt = sp.kron(sp.identity(n), sp.csr_matrix(U)).tocsr(); pairs, _ = partner(Dt)
def spectrum(f, a):
    Dfull = (sp.kron(sp.diags(a * f), sp.identity(d)) @ Dt).tocsr(); ev = []
    for k in keys:
        kp = pairs[k][0]; Dk = Bs[k].conj().T @ (Dfull @ Bc[kp]); Dk = Dk.toarray() if sp.issparse(Dk) else np.asarray(Dk)
        M = np.block([[hb[k], Dk], [Dk.conj().T, -hb[kp].conj()]]); ev += list(np.abs(la.eigvalsh((M + M.conj().T) / 2)))
    return np.sort(ev)
prof_all = sum(np.clip(r * r * TAU ** (-2 * k) - y2, 0, None) for k in range(8))
profs = [('все глубины (одно правило)', prof_all / prof_all.max())] + [('только слой %d' % k, np.clip(r * r * TAU ** (-2 * k) - y2, 0, None) / (r * r * TAU ** (-2 * k))) for k in (1, 2)]
for nm, f in profs:
    for a in [float(x) for x in os.environ.get('AS', '0.1,0.3,1,3').split(',')]:
        ev = spectrum(f, a); low = ev[ev < 0.3]
        print('%-28s a = %-4g: уровней BdG ниже 0.3 — %d (семейство без массы — 16 = 8 × 2 по Намбу); нижние: %s   %.0f с'
              % (nm, a, len(low), ' '.join('%.3f' % x for x in ev[:40:4]), time.time() - T0), flush=True)
print('одно поле: готово   %.0f с' % (time.time() - T0))
