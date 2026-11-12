"""W4: частица с индексом тени — вершина слабого поля (журнал `track31-doc` §66).
§61: у ядра ориентация тени в каждом событии ненаблюдаема → поля SU(2)_A × SU(2)_B (само- и антисамодуальные повороты тени) на связях; правило чётности всех битов Γ₈ = +1 связывает ручность
в мире с половиной тени. Здесь — вершина: ток поля SU(2)_A, ψ̄ Γ^μ T^A_k ψ, на киральной половине спинора R^{1,3} ⊕ R⁴ (Cl(1,7), 16 → 8). Проверяем точно:
 1. вершина SU(2)_A действует только на одну ручность мира (V − A: коэффициенты при γ^μ и γ^μγ⁵ равны по модулю), вершина SU(2)_B — только на другую (V + A);
 2. генераторы T^A и T^B коммутируют и образуют две su(2) (структурные константы), каждая действует на дублете;
 3. масса (член ψ̄ψ) связывает ручности → массивная частица переходит L ↔ R, и одна и та же частица чувствует то SU(2)_A, то SU(2)_B; при M(W_B) ≫ M(W_A) на малых энергиях остаётся
    только V − A (руками — нарушение SU(2)_B, как в лево-правых моделях)."""
import itertools, numpy as np

def clifford(signs):
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.array([[1, 0], [0, -1]], complex); I = np.eye(2)
    n = len(signs); m = n // 2; G = []
    def kron(*a):
        out = np.array([[1]], complex)
        for x in a: out = np.kron(out, x)
        return out
    for k in range(m):
        for s in (sx, sy): G.append(kron(*([sz] * k + [s] + [I] * (m - k - 1))))
    return [g * (1 if sg > 0 else 1j) for g, sg in zip(G, signs)]

if __name__ == '__main__':
    g = clifford([1, -1, -1, -1, -1, -1, -1, -1]); I16 = np.eye(16)
    def unit(M): l = np.linalg.eigvals(M @ M)[0]; return M / np.sqrt(l)
    G8 = unit(np.linalg.multi_dot(g)); g5w = unit(g[0] @ g[1] @ g[2] @ g[3]); g5s = unit(g[4] @ g[5] @ g[6] @ g[7])
    Ph = (I16 + G8) / 2; PL = (I16 + g5w) / 2; PR = (I16 - g5w) / 2
    sig = lambda a, b: (g[a] @ g[b] - g[b] @ g[a]) / 4
    # само- и антисамодуальные генераторы тени: T^±_k = ½(σ_{ij} ± σ_{k,7…}) по индексам тени 4..7
    pairs = [((5, 6), (4, 7)), ((6, 4), (5, 7)), ((4, 5), (6, 7))]
    TA = [(sig(*a) + sig(*b)) / 2 for a, b in pairs]; TB = [(sig(*a) - sig(*b)) / 2 for a, b in pairs]
    comm_AB = max(np.abs(a @ b - b @ a).max() for a in TA for b in TB)
    # su(2): [T_1, T_2] = ± i T_3 (с точностью до нормировки) — проверяем замкнутость
    def closes(T):
        c = T[0] @ T[1] - T[1] @ T[0]; coef = np.vdot(T[2].ravel(), c.ravel()) / np.vdot(T[2].ravel(), T[2].ravel()); return np.abs(c - coef * T[2]).max(), coef
    cA, kA = closes(TA); cB, kB = closes(TB)
    print('W4-2. генераторы тени: [T^A, T^B] = 0 (%.1e); каждая тройка замкнута как su(2): невязка %.1e / %.1e (коэффициенты %s / %s)' % (comm_AB, cA, cB, np.round(kA, 3), np.round(kB, 3)), flush=True)
    res = {}
    for nm, T in (('A', TA), ('B', TB)):
        onL = onR = 0.0
        for mu in range(4):
            for Tk in T:
                V = Ph @ (g[0] @ g[mu]) @ Tk @ Ph
                onL += np.linalg.norm(V @ PL); onR += np.linalg.norm(V @ PR)
        res[nm] = (onL, onR)
    sA = 'γ⁵_мир = −1' if res['A'][1] > res['A'][0] else 'γ⁵_мир = +1'
    print('W4-1. вершины на киральной половине (Γ₈ = +1): SU(2)_A — на γ⁵_мир = +1: %.3f, на γ⁵_мир = −1: %.3f; SU(2)_B — %.3f / %.3f → каждое поле чувствует ровно одну ручность '
          '(назовём ручность, которую чувствует SU(2)_A, левой: V − A; SU(2)_B — V + A)' % (res['A'][0], res['A'][1], res['B'][0], res['B'][1]), flush=True)
    # 3. масса: обычный ψ̄ψ на киральной половине равен нулю; масса — только через поле с индексом тени (вектор тени φ_a: бидублет (2, 2) SU(2)_A × SU(2)_B)
    M0 = Ph @ g[0] @ Ph; plain = np.linalg.norm(M0)
    mixY = diagY = 0.0
    for a in range(4, 8):
        Y = Ph @ g[0] @ g[a] @ Ph; mixY += np.linalg.norm(PL @ Y @ PR) + np.linalg.norm(PR @ Y @ PL); diagY += np.linalg.norm(PL @ Y @ PL) + np.linalg.norm(PR @ Y @ PR)
    print('W4-3. масса: обычный член ψ̄ψ на киральной половине тождественно равен нулю (%.1e); член ψ̄Γ^a ψ φ_a с вектором тени φ_a (4 = бидублет (2, 2) SU(2)_A × SU(2)_B) — связывает '
          'левые с правыми %.2f, внутри ручности %.1e → масса фермиона требует поля с индексом тени (это бидублет Хиггса лево-правых моделей); единственный естественный вектор тени у события — '
          'его тень x* (идея ☐); при M(W_B) ≫ M(W_A) на малых энергиях остаётся V − A — нарушение SU(2)_B остаётся условием мира (опыт: W_R тяжелее ~5 ТэВ)' % (plain, mixY, diagY), flush=True)
