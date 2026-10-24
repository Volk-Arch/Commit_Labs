"""W1б + W2: может ли что-то выбрать левую половину (журнал `track31-doc` §59).
W1б. Спонтанный выбор полем, отличающим самодуальное от антисамодуального:
  1) в мире (лоренцева сигнатура) у любой вещественной 2-формы антисамодуальная часть — комплексно сопряжённая самодуальной: |Σ₊| = |Σ₋| всегда; выбрать половину вещественным полем нельзя
     (нужны комплексные — вейлевские — поля); в тени (евклидовой) части независимы;
  2) но обе SU(2) тени — это сама группа Лоренца (§58): конденсат Σ₊ ≠ 0 в тени не инвариантен относительно бустов кристалла (орбита Σ₊ под случайными словами заполняет сферу) —
     он ломает Лоренц, оставляя лишь U(1) ⊂ SU(2)_L;
  3) выход «гравислабого» объединения — дополнительная внутренняя SU(2), с которой отождествляется половина Лоренца; у кристалла внутреннего коммутанта нет (§32, §53, §57).
W2. Ручность путей из 4 связей как член правила: на языке Дирака антисимметризованное произведение четырёх γ — это ε·γ⁵ (тождество Клиффорда, проверка), т. е. P-нечётный член ранга
  «4 шага» = псевдоскалярная масса iμγ⁵. На решётке с членом Вильсона (наш оператор ближайшего слоя, §35) это «закрученная масса»: её постоянную часть убирает киральный поворот,
  остаётся зависимость угла θ(p) = atan(μ/M(p)) от импульса — физическое нарушение P — и она ∝ p²ā² (исчезает на больших расстояниях)."""
import os, sys, math, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from w1_31 import wedge2, hodge, gens_coef, as_num, quat_split
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.core import TAU, TAU_, SI

def sd_parts(F, sig):
    """2-форма F (антисимметричная 4×4, нижние индексы) → (Σ₊, Σ₋) в базисе пар"""
    idx = list(itertools.combinations(range(4), 2)); v = np.array([F[i, j] for i, j in idx], dtype=complex); H = hodge(idx, sig)
    if sig[1] < 0: return (np.eye(6) - 1j * H) / 2 @ v, (np.eye(6) + 1j * H) / 2 @ v
    return (np.eye(6) + H) / 2 @ v, (np.eye(6) - H) / 2 @ v

def part_W1b(seed=1):
    rs = np.random.default_rng(seed); dM = []; dE = []; conjM = []
    for _ in range(500):
        A = rs.normal(size=(4, 4)); F = A - A.T
        p, m = sd_parts(F, [1, -1, -1, -1]); dM.append(abs(np.linalg.norm(p) - np.linalg.norm(m))); conjM.append(np.abs(np.sort_complex(p[np.abs(p) > 1e-12].conj()) - np.sort_complex(m[np.abs(m) > 1e-12])).max() if (np.abs(p) > 1e-12).sum() == (np.abs(m) > 1e-12).sum() else 0)
        p, m = sd_parts(F, [1, 1, 1, 1]); dE.append(abs(np.linalg.norm(p) - np.linalg.norm(m)))
    print('W1б-1. случайные вещественные 2-формы: в мире | |Σ₊| − |Σ₋| | ≤ %.1e (всегда равны — половины сопряжены), в тени — в среднем %.2f (независимы): '
          'выбрать половину вещественным полем можно только в тени' % (max(dM), np.mean(dE)), flush=True)
    # 2) конденсат Σ₊ в тени под бустами кристалла
    G = gens_coef(); Ss = np.diag([SI, 1, 1, 1]); idx = list(itertools.combinations(range(4), 2)); He = hodge(idx, [1, 1, 1, 1]); Pp = (np.eye(6) + He) / 2
    e, V = np.linalg.eigh(Pp); B3 = V[:, e > 0.5]                                       # базис самодуальных 2-форм тени (3-мерный)
    sig0 = B3 @ np.array([1.0, 0, 0]); dots = []
    for _ in range(3000):
        Ms = np.eye(4)
        for g in rs.integers(0, len(G), 10):
            Bm = as_num(G[g], TAU_).real; Ms = (np.linalg.inv(Bm) if rs.integers(0, 2) else Bm) @ Ms
        L = Ss @ Ms @ np.linalg.inv(Ss); W, _ = wedge2(L.astype(complex)); w = (W.real @ sig0); w3 = B3.T @ w
        dots.append(w3[0] / np.linalg.norm(w3))
    h = np.histogram(dots, bins=5, range=(-1, 1))[0] / len(dots)
    print('W1б-2. конденсат Σ₊ = e₁ в тени под 3000 случайными словами Лоренца: cos угла с исходным распределён %s (равномерно по сфере — 0.2 в каждой полосе): '
          'Σ₊ ≠ 0 не инвариантен — конденсат в тени ломает сам Лоренц (обе SU(2) тени — это Лоренц, §58)' % ' '.join('%.3f' % x for x in h), flush=True)
    print('W1б-3. в «гравислабом» объединении половину Лоренца отождествляют с ДОПОЛНИТЕЛЬНОЙ внутренней SU(2); у кристалла внутренний коммутант — только числа (§32, §53, §57): '
          'второй SU(2) нет — спонтанный выбор левой половины в ядре невозможен; нужна добавка того же типа, что и для цвета (2 внутренних состояния + принцип калибровки)', flush=True)
    return max(dM), float(np.mean(dE)), h

def gammas_E():
    s = [np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]])]; I2 = np.eye(2); Z = np.zeros((2, 2))
    g = [np.block([[Z, -1j * sk], [1j * sk, Z]]) for sk in s] + [np.block([[Z, I2], [I2, Z]])]          # евклидовы, {γμ, γν} = 2δ
    g5 = g[0] @ g[1] @ g[2] @ g[3]; return g, g5

def part_W2(r=1.0, m=0.05, mu=0.05):
    g, g5 = gammas_E(); A = np.zeros((4, 4), dtype=complex); err = 0.0
    for perm in itertools.permutations(range(4)):
        sgn = np.linalg.det(np.eye(4)[list(perm)]); A += sgn * g[perm[0]] @ g[perm[1]] @ g[perm[2]] @ g[perm[3]]
    err = np.abs(A / 24 - g5).max()
    print('W2-1. тождество Клиффорда: антисимметризованное произведение четырёх γ (по 4 шагам пути) = γ⁵ с точностью %.1e — член «ручность пути из 4 связей» = псевдоскалярная масса iμγ⁵' % err, flush=True)
    rows = []
    for pa in (0.02, 0.05, 0.1, 0.2, 0.4, 0.8):
        p = np.array([pa, 0, 0, 0]); M = m + r * (1 - np.cos(p)).sum(); th = math.atan2(mu, M); rows.append((pa, th))
    th0 = math.atan2(mu, m)
    print('W2-2. оператор с членом Вильсона и P-нечётной добавкой (m = %.2f, μ = %.2f в единицах шага): киральный угол θ(p) = atan(μ/M(p)): %s; постоянную часть θ(0) = %.4f убирает поворот ψ → e^{iθγ⁵/2}ψ'
          % (m, mu, ' '.join('p = %.2f: %.4f' % (pa, th) for pa, th in rows), th0), flush=True)
    dev = [(pa, abs(th - th0)) for pa, th in rows]; sl = np.polyfit(np.log([d[0] for d in dev[:3]]), np.log([d[1] for d in dev[:3]]), 1)[0]
    print('   остаток |θ(p) − θ(0)| ∝ p^%.2f (на малых p) — физическое нарушение P только на масштабе шага (как у «закрученной массы» решёточной КХД), на больших расстояниях исчезает; '
          'V − A (связь поля только с левыми) так не получить — нужна киральная калибровочная связь, т. е. выбор W1б' % sl, flush=True)
    return err, sl

if __name__ == '__main__':
    part_W1b(); part_W2()
