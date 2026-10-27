"""Д1-тонкий, шаг 1 (журнал `track31-doc` §182): связи причинного множества «срез → ближайшее будущее» в модели 1 + 6 (одна толстая ось — время, шесть тонких).
События: (t, y), t ∈ Z[τ] (0 < t ≤ TMAX), y — метки самодуального куба (алфавит общий, §101), условие окна t′² + |y′|² < R² (R = r₀ = 1.7654 — то же, что у среза).
Порядок: A ≺ B ⟺ Δt > 0 и Δt² − |Δy|² > 0 (конус включает тонкие направления, §115). Связь A → B: A ≺ B и нет C с A ≺ C ≺ B (канонические «ближайшие соседи» причинного множества).
Срез — события t = 0 (5917 меток). Для представителя каждой орбиты поворотов ищем минимальные элементы его будущего (связи), затем разносим по орбите поворотами.
Сохраняется work/ovlink.npz: связи (индекс метки среза, время, координаты метки слоя), для шага 2 (оператор Σ Γ·Δy по связям)."""
import os, sys, math, time, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from k10_31 import thin_set_r, r_of_rho, numbers
T0 = time.time(); TAU = (1 + 5 ** 0.5) / 2; TAU_ = (1 - 5 ** 0.5) / 2
R = r_of_rho(0.24); TMAX = float(os.environ.get('TMAX', '2.7'))
times = []
for a in range(-6, 8):
    for b in range(-6, 8):
        t = a + b * TAU; tp = a + b * TAU_
        if 1e-9 < t <= TMAX + 1e-9 and abs(tp) < R: times.append((t, tp))
times = sorted(set((round(t, 12), round(tp, 12)) for t, tp in times))
_, c, cp, I0, w0 = thin_set_r(R); Y0 = c[I0]
lay = []
for t, tp in times:
    rb = math.sqrt(R * R - tp * tp); _, c_, cp_, I_, w_ = thin_set_r(rb); lay.append((t, tp, c_[I_]))
print('R = %.4f; времена (t, t′, меток): %s   %.0f с' % (R, ' '.join('(%.3f, %.3f, %d)' % (t, tp, len(Yv)) for t, tp, Yv in lay), time.time() - T0), flush=True)
allT = np.concatenate([np.full(len(Yv), t) for t, tp, Yv in lay]); allY = np.concatenate([Yv for t, tp, Yv in lay])
# орбиты поворотов на 90° (плоскости (0,1), (2,3), (4,5)) по координатам
def rot(y, j): z = y.copy(); z[..., 2*j], z[..., 2*j+1] = -y[..., 2*j+1], y[..., 2*j]; return z
key0 = {tuple(np.round(v, 9)): i for i, v in enumerate(Y0)}; seen = np.zeros(len(Y0), bool); reps = []
for i in range(len(Y0)):
    if seen[i]: continue
    orb = {i}; fr = [i]
    while fr:
        x = fr.pop()
        for j in range(3):
            k = key0[tuple(np.round(rot(Y0[x], j), 9))]
            if k not in orb: orb.add(k); fr.append(k)
    seen[list(orb)] = True; reps.append((i, sorted(orb)))
print('орбит среза: %d' % len(reps), flush=True)
EPS = 1e-9
def links_of(yA):
    d2 = ((allY - yA) ** 2).sum(1); fut = np.where(allT ** 2 - d2 > EPS)[0]
    fut = fut[np.argsort(allT[fut], kind='stable')]; mins = []
    for tv in np.unique(allT[fut]):
        cand = fut[allT[fut] == tv]
        if mins:
            M_ = np.array(mins); dt = tv - allT[M_]; ok = np.ones(len(cand), bool)
            for s in range(0, len(M_), 2000):
                mm = M_[s:s+2000]; dd = ((allY[cand][:, None, :] - allY[mm][None, :, :]) ** 2).sum(2)
                ok &= ~((dt[s:s+2000][None, :] > 0) & (dt[s:s+2000][None, :] ** 2 - dd > EPS)).any(1)
            cand = cand[ok]
        mins += list(cand)
    return np.array(mins, int)
L_from = []; L_to = []
for r_i, (i0, orb) in enumerate(reps):
    lk = links_of(Y0[i0])
    # разнос по орбите: для каждого члена орбиты найти поворот, переводящий представителя в него (поиск в ширину по словам поворотов)
    words = {i0: []}; fr = [i0]
    while fr:
        x = fr.pop()
        for j in range(3):
            k = key0[tuple(np.round(rot(Y0[x], j), 9))]
            if k not in words: words[k] = words[x] + [j]; fr.append(k)
    for k, wd in words.items():
        yb = allY[lk].copy()
        for j in wd: yb = rot(yb, j)
        L_from += [k] * len(lk); L_to.append(np.column_stack([allT[lk], yb]))
    if r_i % 40 == 0: print('   орбита %d/%d: связей у представителя %d   %.0f с' % (r_i, len(reps), len(lk), time.time() - T0), flush=True)
L_from = np.array(L_from); L_to = np.concatenate(L_to)
dt = L_to[:, 0]; dy = L_to[:, 1:] - Y0[L_from]; ady = np.sqrt((dy ** 2).sum(1))
print('связей всего %d (на метку среза: среднее %.1f, мин %d, макс %d)' % (len(L_from), len(L_from) / len(Y0), np.bincount(L_from).min(), np.bincount(L_from).max()), flush=True)
tv, cnt = np.unique(np.round(dt, 6), return_counts=True)
print('по времени шага: %s' % '; '.join('Δt = %.3f: %d' % (a, b) for a, b in zip(tv, cnt)), flush=True)
hv, hc = np.unique(np.round(ady, 3), return_counts=True)
print('|Δy| связей (топ-10): %s' % '; '.join('%.3f: %d' % (a, b) for a, b in sorted(zip(hv, hc), key=lambda x: -x[1])[:10]), flush=True)
nz = (np.abs(dy) > 1e-9).sum(1); nv, ncnt = np.unique(nz, return_counts=True)
print('сколько тонких осей меняет связь: %s' % '; '.join('%d осей: %d' % (a, b) for a, b in zip(nv, ncnt)), flush=True)
np.savez(os.path.join(_D, '..', '..', 'work', 'ovlink.npz'), L_from=L_from, L_to=L_to, Y0=Y0)
print('Д1-тонкий шаг 1: готово   %.0f с' % (time.time() - T0))
