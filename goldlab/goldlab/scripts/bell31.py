"""Трек 3+1, кванты: Белл (CHSH) и Renou на синглете H₂ с приборами из поля (журнал `track31-doc` §28; `instruments31.two_electron(sym=±1)`, `stern_gerlach`).
1. Синглет — не задан: точное нижнее состояние двух электронов H₂ на 6D узлах симметрично по r1 ↔ r2 (по Паули — спин-синглет), и оно ниже нижнего
   антисимметричного (триплет) на J = E_T − E_S > 0 — обмен из кулона и Паули. Молекула разведена — спины остаются в синглете (вне решётки: только спин).
2. Измерение спина — прибор Штерна — Герлаха на решётке счёта: поле вдоль n с градиентом, счётчики — полупространства; из эволюции получаем элементы измерения
   M±(n), наблюдаемая O(n) = M₊ − M₋ (идеал — σ·n). Направления — оси и диагонали куба (своя симметрия кристалла).
3. CHSH: S = E(a, b) + E(a, b′) + E(a′, b) − E(a′, b′), граница Цирельсона 2√2, локальный реализм ≤ 2.
4. Renou (две пары, Алиса — 3 настройки, Чарли — 6, Боб — измерение Белла на своих двух спинах): комплексная КМ 6√2 = 8.485, вещественная ≤ 7.6605.
   Боб: (а) идеальное измерение Белла (руками); (б) из обмена J (тот же J из п. 1: e^{−iJt S₁·S₂}, √SWAP) + поворотов полем + приборов z.
   Вещественный мир = поля только в плоскости xz (поворот вокруг y и измерения в xz — вещественные матрицы): тот же счёт с такими приборами."""
import os, sys, math, time, itertools, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.physics.lattice_qm import two_electron, stern_gerlach
from goldlab.instruments.lattice import h2_nuc_rep
from scipy.linalg import expm

X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Z = np.diag([1, -1]).astype(complex); I2 = np.eye(2); r2 = math.sqrt(2)
def sig(n): n = np.asarray(n, float) / np.linalg.norm(n); return n[0] * X + n[1] * Y + n[2] * Z
SING = np.array([0, 1, -1, 0], complex) / r2                                                       # (|↑↓⟩ − |↓↑⟩)/√2, порядок (1, 2)
BELL = [np.array(v, complex) / r2 for v in ([1, 0, 0, 1], [1, 0, 0, -1], [0, 1, 1, 0], [0, 1, -1, 0])]
WT = [(1, 1, 0, 1), (1, 2, 0, 1), (2, 1, 1, 1), (2, 2, 1, -1), (1, 3, 0, 1), (1, 4, 0, 1), (3, 3, 2, -1), (3, 4, 2, 1), (2, 5, 1, 1), (2, 6, 1, 1), (3, 5, 2, -1), (3, 6, 2, 1)]

def E2(O1, O2, psi=SING): return np.vdot(psi, np.kron(O1, O2) @ psi).real

def renou_T(Eb, As, Cs):
    """T (Renou et al. 2021) для элементов измерения Боба Eb[4] (4×4 на его двух спинах), наблюдаемых Алисы As[3] и Чарли Cs[6]; состояние — два синглета.
    Порядок спинов: A, B1, B2, C."""
    Psi = np.kron(SING, SING); T = 0.0
    for (b1, b2), E in zip(((0, 0), (0, 1), (1, 0), (1, 1)), Eb):
        sg = ((-1) ** b2, (-1) ** b1, (-1) ** (b1 + b2))
        for x, z, k, s in WT: T += s * sg[k] * np.vdot(Psi, np.kron(np.kron(As[x - 1], E), Cs[z - 1]) @ Psi).real
    return T

def best_T(Eb, As, Cs):
    return max(renou_T([Eb[i] for i in pm], As, Cs) for pm in itertools.permutations(range(4)))           # имена исходов Боба — любые

def search_T(Eb, Aset, Cset, restarts=20, seed=0):
    """лучший T при данных приборах: SB[b, i, j] = ⟨A_i ⊗ E_b ⊗ C_j⟩ считается один раз, дальше T линеен по каждой наблюдаемой — подъём по координатам."""
    rs = np.random.default_rng(seed); Psi = np.kron(SING, SING)
    SB = np.array([[[np.vdot(Psi, np.kron(np.kron(a, E), c) @ Psi).real for c in Cset] for a in Aset] for E in Eb]); best = -1e9
    for pm in itertools.permutations(range(4)):
        sb = SB[list(pm)]; W = {}
        for x, z, k, sgn in WT:
            w = np.array([sgn * ((-1) ** b2, (-1) ** b1, (-1) ** (b1 + b2))[k] for b1, b2 in ((0, 0), (0, 1), (1, 0), (1, 1))]); W[(x, z)] = W.get((x, z), 0) + w
        Wt = {key: np.einsum('b,bij->ij', v, sb) for key, v in W.items()}
        tot = lambda ia, ic: sum(Wt[(x, z)][ia[x - 1], ic[z - 1]] for (x, z) in Wt)
        for _ in range(restarts):
            ia = list(rs.integers(0, len(Aset), 3)); ic = list(rs.integers(0, len(Cset), 6)); cur = tot(ia, ic)
            for _ in range(50):
                old = cur
                for x in (1, 2, 3): ia[x - 1] = int(np.argmax(sum(Wt[(xx, z)][:, ic[z - 1]] for (xx, z) in Wt if xx == x)))
                for z in range(1, 7): ic[z - 1] = int(np.argmax(sum(Wt[(x, zz)][ia[x - 1], :] for (x, zz) in Wt if zz == z)))
                cur = tot(ia, ic)
                if cur <= old + 1e-12: break
            best = max(best, cur)
    return best

if __name__ == '__main__':
    T0 = time.time(); A = float(os.environ.get('H2A', '1.4286')); Ng = int(os.environ.get('H2N', '12')); m = 1 / A
    for k in [int(v) for v in os.environ.get('H2K', '2,4').split(',')]:
        nuc = [((0, 0, 0), 1), ((k, 0, 0), 1)]
        eS, e1, ps = two_electron(Ng, m, nuc, vec=True, sym=+1); eT, _ = two_electron(Ng, m, nuc, sym=-1); e0, _, p0 = two_electron(Ng, m, nuc, vec=True)
        p0 = p0.astype(np.float64); asym = np.linalg.norm(p0 - p0.transpose(3, 4, 5, 0, 1, 2)) / np.linalg.norm(p0) / 2
        print('H₂, R = %d ā (%.2f a₀), окно %d³: нижнее без условий %.5f; симметричное (синглет) %.5f; антисимметричное (триплет) %.5f; J = E_T − E_S = %.5f хартри; '
              'антисимметричная доля нижнего %.1e   %.0f с' % (k, k / A, Ng, (e0 + h2_nuc_rep(Ng, k)) / m, (eS + h2_nuc_rep(Ng, k)) / m, (eT + h2_nuc_rep(Ng, k)) / m, (eT - eS) / m, asym, time.time() - T0), flush=True)
        J = (eT - eS) / m
    sg = dict(F=0.2, s=3.0, T=10.0); dev = {}
    dirs = {'z': (0, 0, 1), 'x': (1, 0, 0), 'y': (0, 1, 0), 'z+x': (1, 0, 1), 'z−x': (-1, 0, 1), 'z+y': (0, 1, 1), 'z−y': (0, -1, 1), 'x+y': (1, 1, 0), 'x−y': (1, -1, 0)}
    for nm, n in dirs.items():
        Mp, Mm = stern_gerlach(48, 1.0, n, **sg); dev[nm] = (Mp, Mm, Mp - Mm)
    eff = {nm: np.trace(v[2] @ sig(dirs[nm])).real / 2 for nm, v in dev.items()}
    print('приборы Штерна — Герлаха (решётка 48³, сила 0.2, время 10): эффективность ⟨O(n), σ·n⟩ = %s; отклонение от η·σ·n ≤ %.1e   %.0f с'
          % (' '.join('%s %.4f' % (k, v) for k, v in eff.items()), max(np.abs(v[2] - eff[k] * sig(dirs[k])).max() for k, v in dev.items()), time.time() - T0), flush=True)
    O = {k: v[2] for k, v in dev.items()}
    S = E2(O['z'], O['z+x']) + E2(O['z'], O['z−x']) + E2(O['x'], O['z+x']) - E2(O['x'], O['z−x'])
    print('== CHSH на синглете H₂, приборы из поля (a = z, a′ = x, b = (z+x)/√2, b′ = (z−x)/√2): |S| = %.4f (Цирельсон 2√2 = 2.8284; локальный реализм ≤ 2; '
          'с этими приборами идеал 2√2·η² = %.4f)' % (abs(S), 2 * r2 * eff['z'] * eff['z+x']), flush=True)
    As = [O['z'], O['x'], O['y']]; Cs = [O['z+x'], O['z−x'], O['z+y'], O['z−y'], O['x+y'], O['x−y']]
    Eid = [np.outer(b, b.conj()) for b in BELL]
    print('== Renou, Боб — идеальное измерение Белла (руками): T = %.4f (комплексная КМ 8.485; вещественная ≤ 7.6605; опыт 2022: 7.83 ± 0.03)   %.0f с' % (best_T(Eid, As, Cs), time.time() - T0), flush=True)
    # Боб из обмена: CZ = (Z⊗Z)·R_z ⊗ R_z · √SWAP · (R_z(π) ⊗ 1) · √SWAP (обмен e^{−iJt S₁·S₂}, Jt = π/2), H — поворот на π вокруг (x+z)/√2 — всё поля
    SS = (np.kron(X, X) + np.kron(Y, Y) + np.kron(Z, Z)) / 4; Uh = expm(-1j * (math.pi / 2) * SS); rz = lambda f: expm(-1j * f * Z / 2)
    CZ = np.kron(Z, Z) @ np.kron(rz(-math.pi / 2), rz(math.pi / 2)) @ Uh @ np.kron(rz(-math.pi), I2) @ Uh; CZ = CZ / CZ[0, 0]
    Hd = expm(-1j * (math.pi / 2) * sig((1, 0, 1))) * 1j; CN = np.kron(I2, Hd) @ CZ @ np.kron(I2, Hd); U = np.kron(Hd, I2) @ CN
    Mz = [dev['z'][0], dev['z'][1]]; Eex = [U.conj().T @ np.kron(Mz[s1], Mz[s2]) @ U for s1 in (0, 1) for s2 in (0, 1)]
    print('   обмен: J = %.5f хартри (R = последнее), √SWAP за t = π/(2J) = %.1f ат. ед.; CZ из обмена и полей — отличие от точного %.1e' % (J, math.pi / (2 * J), np.abs(CZ - np.diag([1, 1, 1, -1])).max()), flush=True)
    print('== Renou, Боб — обмен + поля + приборы z: T = %.4f   %.0f с' % (best_T(Eex, As, Cs), time.time() - T0), flush=True)
    angs = np.arange(0, 180, 15); xz = [Mp - Mm for Mp, Mm in (stern_gerlach(48, 1.0, (math.sin(math.radians(a)), 0, math.cos(math.radians(a))), **sg) for a in angs)]
    Tr = search_T(Eex, xz, xz, restarts=6); Tc = search_T(Eex, xz + [O['y'], O['z+y'], O['z−y'], O['x+y'], O['x−y']], xz + [O['y'], O['z+y'], O['z−y'], O['x+y'], O['x−y']], restarts=6)
    print('== вещественный мир (поля только в плоскости xz, 12 направлений через 15°): лучший T = %.4f (≤ 7.6605); с осью y: %.4f (> 7.66 — нужны комплексные числа, их даёт поле вдоль y)   %.0f с'
          % (Tr, Tc, time.time() - T0), flush=True)
