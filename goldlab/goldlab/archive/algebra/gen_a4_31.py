"""Г1: внутренняя группа A₄ × Z₂² (по модулю 2, §53) как симметрия поколений — проверки (журнал `track31-doc` §54).
 1. [группа] «Копийный индекс»: событие лежит в одном из четырёх классов смежности по прямой L = {0, u, τu, τ²u} (сдвиги L — Клейн V₄, растяжение ×τ — Z₃; вместе A₄).
    Амплитуды на четырёх копиях: 4 = 1 + 3 (тройка — неприводимое представление A₄: три нетривиальных характера Клейна, которые Z₃ переставляет по кругу) — проверка характерами.
 2. [динамика, вероятностно] Уважает ли порядок эту симметрию: если A₄ — симметрия динамики, то связи с разностями d, d + u, d + τu, d + τ²u (один класс смежности) встречаются
    одинаково часто (V₄), а классы смежности, переводимые друг в друга ×τ, — тоже (Z₃). Мир ядра, ромб; χ² против равномерного.
 3. [смешивание] Стандартное следствие A₄ для поколений: остаточная Z₃ в одном секторе и Z₂ в другом — один столбец матрицы смешивания (1, 1, 1)/√3 (трибимаксимальное TM2):
    sin²θ₁₂ = 1/(3cos²θ₁₃); сравнение с NuFIT 6.0."""
import os, sys, math, itertools, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import worlds as Wd
TAU = (1 + 5 ** .5) / 2
EXP = {1: 0, 2: 1, 3: 2}; LOG = {0: 1, 1: 2, 2: 3}                   # коды F₄: 0, 1, τ (2), τ² = τ + 1 (3); умножение через показатели
def fmul(a, b): return 0 if a == 0 or b == 0 else LOG[(EXP[a] + EXP[b]) % 3]

def part1():
    w = np.exp(2j * math.pi / 3)
    V4 = [0, 1, 2, 3]                                                  # элементы F₄ = точки «копий»; сдвиги — сложение (XOR)
    G = [(a, nu) for a in (1, 2, 3) for nu in V4]                      # x ↦ a·x + ν (a ∈ Z₃ = F₄*, ν ∈ V₄) — группа A₄ (12)
    act = lambda g, x: fmul(g[0], x) ^ g[1]
    def mat(g):
        M = np.zeros((4, 4));
        for x in V4: M[act(g, x), x] = 1
        return M
    chi_perm = np.array([np.trace(mat(g)) for g in G])
    triv = np.ones(12); n_triv = (chi_perm * triv).sum() / 12
    chi3 = chi_perm - triv; norm3 = (chi3 * chi3).sum() / 12
    # 1′, 1″: характеры через Z₃ (a = τ^k ↦ ω^k)
    chi1p = np.array([w ** EXP[g[0]] for g in G]); m1p = abs((chi_perm * chi1p.conj()).sum() / 12)
    print('Г1-1. A₄ на четырёх копиях (x ↦ a·x + ν, a ∈ {1, τ, τ²}, ν ∈ L): характер перестановки %s; кратность синглета %.0f, 1′ — %.0f; ⟨χ₃, χ₃⟩ = %.3f '
          '(1 — тройка неприводима) → 4 копии = 1 + 3' % (' '.join('%.0f' % c for c in chi_perm), n_triv, m1p, norm3), flush=True)
    return G

def part2(rho=4.0, H=9.0):
    w = Wd.gold31(rho, 'diamond', H=H); X = w.X.copy(); X[:, 0] /= math.sqrt(TAU); n = len(X)
    co = np.zeros(X.shape + (2,), int)
    for bb in range(-80, 81):
        aa = np.round(X - bb * TAU); ok = np.abs(aa + bb * TAU - X) < 1e-7; co[ok, 0] = aa[ok]; co[ok, 1] = bb
    code = (co[..., 0] % 2) + 2 * (co[..., 1] % 2)
    Xs = w.X; d = Xs[None, :, :] - Xs[:, None, :]; C = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12); del d
    Cf = C.astype(np.float32); link = C & ((Cf @ Cf) < 0.5); del Cf
    D = code[None, :, :] ^ code[:, None, :]
    u = (1, 3, 3, 3); Lc = [(0, 0, 0, 0), u, tuple(fmul(2, k) for k in u), tuple(fmul(3, k) for k in u)]
    ellc = lambda v: fmul(3, v[0]) ^ v[1] ^ v[2] ^ v[3]                # ℓ(v) = τ²t + x + y + z
    key = lambda v: v[0] * 64 + v[1] * 16 + v[2] * 4 + v[3]
    allv = list(itertools.product(range(4), repeat=4)); coset = {}
    for v in allv:
        rep = min(key(tuple(a ^ b for a, b in zip(v, l))) for l in Lc); coset[key(v)] = rep
    Dk = D[..., 0] * 64 + D[..., 1] * 16 + D[..., 2] * 4 + D[..., 3]
    print('Г1-2. мир ядра 3+1, ρ = %g, ромб H = %g: событий %d, связей %d, отношений %d' % (rho, H, n, link.sum(), C.sum()), flush=True)
    for nm, M in (('связи', link), ('все отношения', C)):
        h = np.bincount(Dk[M], minlength=256).astype(float); tot = h.sum()
        stats = []; chi2 = 0.0; dof = 0
        for rep in sorted(set(coset.values())):
            mem = [k for k in range(256) if coset[k] == rep]; c = h[mem]
            if c.sum() < 40: continue
            v = allv[rep]; e = c.mean(); chi2 += ((c - e) ** 2 / e).sum(); dof += 3
            stats.append((ellc(v), c.sum() / tot, (c.max() - c.min()) / e))
        sp0 = [s for l, f, s in stats if l == 0]; sp1 = [s for l, f, s in stats if l != 0]
        from scipy.stats import chi2 as CH
        p = CH.sf(chi2, dof)
        # Z₃: доли классов смежности с ℓ = 1, τ, τ²
        fl = [sum(f for l, f, s in stats if l == k) for k in (1, 2, 3)]
        print('   %s: внутри классов смежности по L (сдвиги V₄) — разброс (max − min)/среднее: при ℓ = 0 %.2f, при ℓ ≠ 0 %.2f (медиана); χ² = %.0f на %d степеней, p = %.1e; '
              'доли по ℓ = 1 / τ / τ²: %.4f / %.4f / %.4f' % (nm, np.median(sp0) if sp0 else float('nan'), np.median(sp1) if sp1 else float('nan'), chi2, dof, p, *fl), flush=True)
    print('   (если бы A₄ была симметрией динамики: разброс ~ шум 2/√N, p ~ 0.5, доли по ℓ равны)', flush=True)

def part3():
    w = np.exp(2j * math.pi / 3)
    F = np.array([[1, 1, 1], [1, w, w * w], [1, w * w, w]]) / math.sqrt(3)       # собственный базис Z₃ (цикл характеров) в базисе характеров Клейна
    g = np.diag([1, -1, -1])                                                    # элемент Клейна в тройке: характеры (+, −, −)
    ev, V = np.linalg.eigh(g); fixed = V[:, np.argmax(ev)]                      # единственный собственный вектор с +1 — фиксированный столбец
    col = np.abs(F.conj().T @ fixed) ** 2
    s13 = 0.02195; s12_pred = 1 / (3 * (1 - s13)); s12, e12 = 0.307, 0.012
    print('Г1-3. остаточные Z₃ (один сектор) и Z₂ ⊂ Клейна (другой): фиксированный столбец |U|² = %s (трибимаксимальный, TM2) → sin²θ₁₂ = 1/(3cos²θ₁₃) = %.4f при sin²θ₁₃ = %.5f; '
          'NuFIT 6.0: %.3f ± %.3f — отклонение %.1fσ; θ₂₃ и фаза — свободны (один параметр)' % (' '.join('%.4f' % x for x in col), s12_pred, s13, s12, e12, (s12_pred - s12) / e12), flush=True)

if __name__ == '__main__':
    part1(); part2(); part3()
