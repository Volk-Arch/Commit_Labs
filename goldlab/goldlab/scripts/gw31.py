"""П: гравитационная волна во времени — сцена для лаборатории (журнал `track31-doc` §130).
События среза золотого мира (кристалл Z[τ]², круглое окно) в плоскости (x, z); волна идёт поперёк плоскости (вдоль y), поляризация «+»: собственные расстояния x·(1 + h/2), z·(1 − h/2),
h = h₀ sin(2πt/T). Кольцо пробных событий — события кристалла у окружности радиуса 14. Приборы: ΔL/L вдоль x и вдоль z по самим событиям (противоположные точки кольца) против h/2.
Амплитуда преувеличена (h₀ = 0.25) — это кинематика волны на событиях; скорость c и жёсткость G — счёт §129–130."""
import os, sys, json, math, base64, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.core import numbers
if __name__ == '__main__':
    N = 80; h0 = 0.25; Tp = 60.0; nf = 61; ts = np.linspace(0, 2 * Tp, nf)
    r = math.sqrt(5 * 0.25 / math.pi); c, cp = numbers(-36, 36, -r, r); I, J = np.nonzero(cp[:, None] ** 2 + cp[None, :] ** 2 <= r * r)
    P = np.column_stack([c[I], c[J]]) * 1.0; P = P[np.abs(P).max(1) < 34]
    rad = np.hypot(P[:, 0], P[:, 1]); ang = np.arctan2(P[:, 1], P[:, 0]); ring = []
    for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        cand = np.argsort(np.abs(rad - 14) + 3 * np.abs(np.angle(np.exp(1j * (ang - a)))))[0]; ring.append(cand)
    ring = np.array(ring); ix = ring[np.argmin(np.abs(P[ring, 1]) + 10 * (P[ring, 0] < 0))]; ixm = ring[np.argmin(np.abs(P[ring, 1]) + 10 * (P[ring, 0] > 0))]
    iz = ring[np.argmin(np.abs(P[ring, 0]) + 10 * (P[ring, 1] < 0))]; izm = ring[np.argmin(np.abs(P[ring, 0]) + 10 * (P[ring, 1] > 0))]
    Lx0 = np.linalg.norm(P[ix] - P[ixm]); Lz0 = np.linalg.norm(P[iz] - P[izm])
    U = np.zeros((nf, N, N), np.float64); nuc = []; ser = {'h/2 (задано)': [], 'ΔL/L вдоль x по событиям': [], 'ΔL/L вдоль z по событиям': []}
    gx, gz = np.meshgrid(np.arange(N) - N / 2 + 0.5, np.arange(N) - N / 2 + 0.5, indexing='ij')
    for f, t in enumerate(ts):
        h = h0 * math.sin(2 * math.pi * t / Tp); Q = P * np.array([1 + h / 2, 1 - h / 2])
        for q in Q:
            if abs(q[0]) < N / 2 - 1 and abs(q[1]) < N / 2 - 1:
                i0, k0 = int(q[0] + N / 2), int(q[1] + N / 2)
                sl = (slice(max(i0 - 2, 0), min(i0 + 3, N)), slice(max(k0 - 2, 0), min(k0 + 3, N)))
                U[f][sl] += np.exp(-((gx[sl] - q[0]) ** 2 + (gz[sl] - q[1]) ** 2) / 0.35)
        nuc.append([[float(Q[i, 0]), 0.0, float(Q[i, 1])] for i in ring])
        ser['h/2 (задано)'].append(h / 2); ser['ΔL/L вдоль x по событиям'].append(float(np.linalg.norm(Q[ix] - Q[ixm]) / Lx0 - 1)); ser['ΔL/L вдоль z по событиям'].append(float(np.linalg.norm(Q[iz] - Q[izm]) / Lz0 - 1))
    U8 = np.round(255 * np.sqrt(U / U.max())).astype(np.uint8)
    ex = max(abs(a - b) for a, b in zip(ser['ΔL/L вдоль x по событиям'], ser['h/2 (задано)']))
    rec = dict(name='гравитационная волна проходит через кристалл (амплитуда преувеличена)', note='амплитуда h₀ = 0.25 — примерно в 10²⁰ раз больше, чем у волн, которые ловит LIGO (h ~ 10⁻²¹): иначе деформацию не увидеть глазом', ref='§129–130: скорость волн c (точная группа Γ), жёсткость — то же G, что у дефекта (до 2 %)',
               check='ΔL/L вдоль x = +h/2, вдоль z = −h/2 (поляризация «+»), расхождение %.1e; амплитуда 0.25 преувеличена (у настоящих волн h ~ 10⁻²¹)' % ex, N=N, a0=None, t=[float(x) for x in ts], frames=base64.b64encode(U8.tobytes()).decode(), shape=list(U8.shape),
               nuclei=nuc, tm=[float(x) for x in ts], series=ser, objects=[{'kind': 'гравитационная волна (поляризация +, вдоль y)', 'h0': h0, 'period': Tp}, {'kind': 'кольцо из 16 событий кристалла', 'pos': [0, 0, 0]}])
    fn = os.environ.get('SCENES_FILE') or os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'scenes.json')
    try: old = json.load(open(fn, encoding='utf-8'))
    except Exception: old = []
    old = [x for x in old if x.get('name') != rec['name']] + [rec]; json.dump(old, open(fn, 'w', encoding='utf-8'), ensure_ascii=False)
    print('П-волна. событий в кадре %d, кольцо 16; ΔL/L вдоль x и z против ±h/2: расхождение %.1e; сцена записана (всего %d)' % (len(P), ex, len(old)), flush=True)
