"""К1–К3: 10D-кинетика — тонкий сектор (журнал `track31-doc` §115).
Порядок («раньше» ⟺ разность в конусе) зависит только от мировых координат и одинаков по всем 9 пространственным направлениям ⇒ любая кинетика из порядка у тонких направлений —
та же, что у толстых; её надо лишь посадить на настоящие точки тонкого алфавита. Кристалл — вариант D (пара ν^cν^c, §113): самодуальный куб, золотой алфавит, ρ* = 0.24.
К1. Скалярный оператор на тонком множестве: узлы — метки y ∈ A⁶ (мировые значения, тень в окне), мера — вес метки w_y = (r² − |y′|²)² (доля событий), рёбра — соседние значения
    алфавита по одной оси, жёсткость ребра — средний вес / h² (h — мировое расстояние). Задача K φ = m² W φ: нулевая мода? массы тонких мод против обрезки 4D (π/a, a — шаг слоя).
    Затем второй прибор шага: запутанность с честной башней тонких мод — Σ_k s(m_k a)/s(0) (коэффициент площади массивного скаляра на решётке счёта, как `ga2_31`).
К3. Мера меток при бусте мира: доли меток в бустованной толстой области против точных весов."""
import os, sys, math, time, numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as sla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from b3_31 import numbers
from g2_31 import r_of_rho
from g3_31 import stats

def thin_set(rho, k=6):
    r = r_of_rho(rho); c, cp = numbers(-r, r, -r, r); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c)
    I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < r * r; I = I[ok]; w = (r * r - Q[ok]) ** 2
    return r, c, cp, I, w / w.sum()

def thin_set_r(rb, k=6, rax=None):
    """окно тонких события с толстой тенью x′ (§101, §180↺): самодуальный куб по осям (|y| ≤ r₀ и |y′| ≤ r₀, r₀ — общий) и шар тени радиуса rb = √(R² − |x′|²).
    rax — граница куба по осям (по умолчанию r₀ = r_of_rho(0.24)); RAXSHRINK=1 в окружении — старый (ошибочный) вариант §180, где сужался и алфавит."""
    import os as _os
    if rax is None: rax = rb if _os.environ.get('RAXSHRINK') else r_of_rho(0.24)
    c, cp = numbers(-rax, rax, -rax, rax); o = np.argsort(c); c, cp = c[o], cp[o]; m = len(c)
    I = np.indices((m,) * k).reshape(k, -1).T; Q = (cp[I] ** 2).sum(1); ok = Q < rb * rb; I = I[ok]; w = (rb * rb - Q[ok]) ** 2
    return rb, c, cp, I, w / w.sum()

def thin_laplacian(c, I, w):
    m = len(c); key = {tuple(v): i for i, v in enumerate(I)}; rows, cols, vals = [], [], []
    for i, v in enumerate(I):
        for ax in range(I.shape[1]):
            for step in range(1, m):                                        # ближайшая СУЩЕСТВУЮЩАЯ метка вдоль оси (соседнее значение может быть вне окна тени)
                if v[ax] + step >= m: break
                u = v.copy(); u[ax] += step; j = key.get(tuple(u))
                if j is not None:
                    h = c[v[ax] + step] - c[v[ax]]; kap = 0.5 * (w[i] + w[j]) / h ** 2
                    rows += [i, j, i, j]; cols += [i, j, j, i]; vals += [kap, kap, -kap, -kap]; break
    n = len(I); return sp.csr_matrix((vals, (rows, cols)), shape=(n, n)), sp.diags(w)

def s_mass(Ms, N=48, nk=12):
    """коэффициент площади массивного вещественного скаляра на кубической решётке (соседи), на ā² — как `ga2_31.scalar_coeff`, с массой M (в единицах 1/ā)."""
    from ga2_31 import S_boson
    kx = 2 * np.pi * (np.arange(N) + 0.5) / N; A = np.arange(N // 2); D = A[:, None] - A[None, :]; ph = np.cos(kx[None, None, :] * D[..., None]); ks = 2 * np.pi * (np.arange(nk) + 0.5) / nk
    out = []
    for M in Ms:
        tot = 0.0
        for ky in ks:
            for kz in ks:
                w = np.sqrt(4 * np.sin(kx / 2) ** 2 + 4 * np.sin(ky / 2) ** 2 + 4 * np.sin(kz / 2) ** 2 + M * M); X = (ph / w).sum(-1) / (2 * N); P = (ph * w).sum(-1) / (2 * N)
                tot += S_boson(np.sqrt(np.maximum(np.linalg.eigvals(X @ P).real, 0.25)))
        out.append(tot / nk ** 2 / 2)
    return np.array(out)

if __name__ == '__main__':
    T0 = time.time(); rho = float(os.environ.get('RHO', '0.24')); r, c, cp, I, w = thin_set(rho); e = stats(rho)
    print('К1-0. ρ = %.3f (r = %.3f): алфавит оси (мир) %s; тонких меток %d; шаг слоя a = %.3f, всех событий ā₄ = %.3f (единицы мира)'
          % (rho, r, ' '.join('%+.3f' % x for x in c), len(I), e['a'], e['a4']), flush=True)
    K, W = thin_laplacian(c, I, w); n = K.shape[0]; kk = min(n - 2, int(os.environ.get('NEIG', '1200')))
    vals = np.sort(sla.eigsh(K, k=kk, M=W, sigma=-1e-3, which='LM', return_eigenvectors=False))
    m = np.sqrt(np.maximum(vals, 0)); cut = math.pi / e['a']; cut4 = math.pi / e['a4']
    print('К1-1. спектр тонких масс (1/единица мира): нулевая мода m₀ = %.2e (%s); первые массы %s; обрезка 4D: π/a = %.2f, π/ā₄ = %.2f; мод легче π/a — %d, легче π/ā₄ — %s (из %d найденных, всего меток %d)'
          % (m[0], 'есть' if m[0] < 1e-3 else 'НЕТ', ' '.join('%.2f' % x for x in m[1:9]), cut, cut4, int((m < cut).sum()), str(int((m < cut4).sum())) + ('+' if m[-1] < cut4 else ''), kk, n), flush=True)
    # второй прибор шага с честной башней: на решётке шага a масса моды — m·a
    Mg = np.linspace(0, 6, 25); sg = s_mass(Mg); s0 = sg[0]; fr = np.interp(m * e['a'], Mg, sg / s0, right=0.0); S_rel = float(fr.sum())
    print('К1-2. коэффициент площади массивного скаляра s(M)/s(0): %s; сумма по тонкой башне Σ s(m_k a)/s(0) = %.1f ⇒ запутанность: a/ℓ_P = 4.9·√%.1f = %.1f; Калуца — Клейн (§114): a/ℓ_P = %.1f'
          % (' '.join('%.1f→%.2f' % (x, y) for x, y in zip(Mg[::4], (sg / s0)[::4])), S_rel, S_rel, 4.9 * math.sqrt(S_rel), e['a'] / 0.0402), flush=True)
    # К3: доли меток при бусте — события 10D-кристалла в бустованной области (малая проверка): метка — по тонким координатам
    from goldlab.world.core import crystal
    from ga1_31 import lorentz
    import itertools
    rs = np.random.default_rng(7); res = []
    for eta, h in ((0.0, 1.6), (0.6, 1.6), (0.0, 2.6), (0.6, 2.6), (0.0, 3.4), (0.6, 3.4)):
        Lam = lorentz(rs, eta) if eta > 0 else np.eye(4)
        lo_ = np.array([-h] * 4); hi_ = np.array([h] * 4); cor = np.array(list(itertools.product(*zip(lo_, hi_)))) @ np.linalg.inv(Lam).T; blo, bhi = cor.min(0) - .05, cor.max(0) + .05
        X = crystal([(blo[k], bhi[k]) for k in range(4)] + [(-r, r)] * 6, r); Y = X[:, :4] @ Lam.T; sel = (np.abs(Y) < h).all(1); Tn = X[sel, 4:]
        cls = np.round(np.abs(Tn), 3); zero = float((cls == 0).mean()); one = float((np.abs(cls - 1) < 1e-3).mean())
        res.append((eta, len(Tn), zero, one, h))
    pz = float(sum(w[(c[I] == 0).sum(1) > -1] * ((c[I] == 0).mean(1)))); p1 = float(sum(w * (np.abs(np.abs(c[I]) - 1) < 1e-6).mean(1)))
    last = [x for x in res if x[4] == res[-1][4]]
    print('К3. мера меток при бусте (доля тонких координат = 0; точный вес %.3f): %s ⇒ на самом большом ящике без буста / с бустом: %.3f / %.3f — %s'
          % (pz, '; '.join('ящик %.1f, буст %.1f: %.3f (событий %d)' % (hh, et, z, nn) for et, nn, z, o, hh in res), last[0][2], last[1][2],
             'нормировка сохраняется (разница %.3f; смещение малого ящика уходит с размером)' % abs(last[0][2] - last[1][2]) if abs(last[0][2] - last[1][2]) < 0.02 else 'НЕ сохраняется'), flush=True)
    print('   %.0f с' % (time.time() - T0), flush=True)
