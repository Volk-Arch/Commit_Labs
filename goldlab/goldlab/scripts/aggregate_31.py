"""§397: частица — агрегат своих цепочек (мысль пользователя: как в event sourcing состояние — свёртка по всем событиям потока).
(а) Одна ли масса? По §395 у цепочек одной метки частота поворотов разная: f(q′) = min(1, g/(1 − u)), g = τ⁻² (k = 1, y′ = 0), u = |q′|²/A равномерно. Модель: решётка L×L, ряд y — цепочка,
    события поворота вдоль ряда квазипериодичны с плотностью f(y); масса θ на событии поворота. Дирак 2D (sin-производные, кольцо): переходы между цепочками есть (2D) или нет (каждая
    цепочка — своя 1+1). Сверка: та же решётка с ровной массой θ·⟨f⟩ (⟨f⟩ — среднее по событиям).
(б) Сумма или среднее по меткам? На настоящих 5917 метках (тот же счёт, что у автомата масс), f — доля поворотов метки (P₁ §338). Прочтения массы поколения:
    A — среднее по меткам; D — диагональ с нулём семейства (§337); S — сумма (канон C(k)); R — поворот «уйти с метки y, прийти на метку y′» с амплитудой √f_y·√f_y′ (ранг один),
    масса — его значение на частице: (Σ a_y √f_y)², a — ровный профиль 1/√N или настоящий нуль семейства; I — метки независимы, вероятности (§341)."""
import os, sys, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
tau = (1 + 5 ** .5) / 2; lt = np.log(tau)
def part_a(L=160):
    y = np.arange(L); u = (y * tau) % 1.0; f = np.minimum(1.0, tau ** -2 / np.maximum(1 - u, 1e-12))
    deep = ((np.arange(L)[None, :] * tau + y[:, None] * tau ** 2) % 1.0) < f[:, None]
    print('(а) L = %d: доля поворотов по цепочкам от %.3f до %.3f, среднее по событиям ⟨f⟩ = %.4f' % (L, f.min(), f.max(), deep.mean()))
    sx = sp.csr_matrix([[0, 1], [1, 0]]); sy = sp.csr_matrix([[0, -1j], [1j, 0]]); sz = sp.csr_matrix([[1, 0], [0, -1]])
    def D1(n): S = sp.diags([np.ones(n - 1), np.ones(1)], [1, -(n - 1)], shape=(n, n)); return (S - S.T) / 2j
    I = sp.identity(L); Px = sp.kron(I, D1(L)); Py = sp.kron(D1(L), I)
    H = lambda m: (sp.kron(Px, sx) + sp.kron(Py, sy) + sp.kron(sp.diags(m.ravel()), sz)).tocsc()
    low = lambda Hm, k=8: np.sort(np.abs(sla.eigsh(Hm, k=k, sigma=1e-7, return_eigenvectors=False)))
    for th in (0.03, 0.1, 0.3):
        m = th * deep.astype(float); e = low(H(m)); e0 = low(H(np.full((L, L), th * deep.mean())))
        g1 = [np.abs(sla.eigsh((sp.kron(D1(L), sx) + sp.kron(sp.diags(m[yy]), sz)).tocsc(), k=2, sigma=1e-7, return_eigenvectors=False)).min() for yy in range(0, L, 8)]
        print('   θ = %.2f: 2D щель/θ = %.4f (⟨f⟩ = %.4f, min f = %.3f); нижние уровни 2D / ровная масса: %s; цепочки порознь: щель/θ от %.3f до %.3f'
              % (th, e[0] / th, deep.mean(), f.min(), ' '.join('%.3f' % v for v in (e / e0)[::2]), min(g1) / th, max(g1) / th))
def part_b():
    import os as _os, sys as _sys; _sys.path.insert(0, _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..', '..'))
    from goldlab.instruments.thin_families import R2, Nt, t2, rk, amp
    P1 = lambda a, r2: (lambda u: 2 * u - u * u)(np.clip(a / r2, 0, 1)); f = lambda k: (t2 < rk(k)) * P1(rk(k), R2 - t2); N = lambda k: (Nt * (t2 < rk(k))).sum()
    rows = (('A', 'среднее по меткам', lambda k: (Nt * f(k)).sum() / N(k)), ('D', 'диагональ, нуль семейства', lambda k: (Nt * amp[k] ** 2 * f(k)).sum()),
            ('S', 'сумма по меткам (канон C(k))', lambda k: (Nt * f(k)).sum()), ('Ru', 'ранг один, ровный профиль', lambda k: (Nt * np.sqrt(f(k))).sum() ** 2 / N(k)),
            ('Rz', 'ранг один, нуль семейства', lambda k: (Nt * amp[k] * np.sqrt(f(k))).sum() ** 2), ('I', 'метки независимы, вероятности', lambda k: (Nt * f(k)).sum() ** 2))
    print('(б) опыт (часть 10, §338): ×28.8…30.3, ×50.9 ± 0.9')
    for key, nm, fn in rows:
        c = np.array([fn(k) for k in range(3)]); a, b = c[0] / c[1], c[1] / c[2]
        print('   %-3s %-32s %10.4g %9.4g %8.4g | ×%.2f, ×%.2f (τ^%.2f, τ^%.2f) %s' % (key, nm, *c, a, b, np.log(a) / lt, np.log(b) / lt, '✓' if 28.3 < a < 30.8 and 49.5 < b < 52 else '✗'))
if __name__ == '__main__':
    t0 = time.time(); part_b(); part_a(int(os.environ.get('L', 160))); print('агрегат: готово (%.0f с)' % (time.time() - t0))
