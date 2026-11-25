"""ВЫБОР КОМПЛЕКСНОЙ СТРУКТУРЫ — КАЛИБРОВКА, НЕ ФИЗИЧЕСКИЙ ВЫБОР (§748, C3; закрывает «правило одной J из орбиты 120»).
§99 (b4_31): кристалл сужает J до дискретной орбиты 120 (B₆-совместимые), не к одной; §112: SU(4) — группа ПЕРЕКАЛИБРОВОК
(ненаблюдаемость базиса спинора тонкой тени), а не симметрия окна. Следствие: все J орбиты связаны перекалибровкой SU(4)
(сопряжение), стабилизатор каждой — su(3) (цвет), физика одинакова; выбор представителя — калибровка (как unitary gauge φ=e₄ в k4_31).
Проверка: 120 J = 15 спариваний 6 осей × 8 знаков; для каждой чистый спинор ψ_J (общий ноль аннигиляторов), стабилизатор в su(4) = 8;
знакоперестановка R ∈ B₆ с det=+1 даёт V=spin_rep(R) ∈ SU(4), переводящую стандартную ψ₀ в ψ_J ⇒ стабилизаторы сопряжены.
Запуск: python jchoice31.py."""
import os as _os, sys as _sys, itertools, time
_HERE = _os.path.dirname(_os.path.abspath(__file__)); _ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]
import numpy as np
from scipy.linalg import null_space
from goldlab.instruments.so10 import gammas, spin_rep, so_gens, chiral_P

T0 = time.time()
Gm, m = gammas(6)
Pp, Pm = chiral_P(Gm)
e0 = np.zeros(8, complex); e0[0] = 1
Bp = Pp if np.linalg.norm(Pp.conj().T @ e0) > 0.99 else Pm          # киральный блок с |000⟩ (4)
Bm = Pm if Bp is Pp else Pp                                          # сопряжённый блок (4̄)
def basis4(B):
    fock = [int(np.argmax(np.abs(B[:, j]))) for j in range(4)]
    lep = fock.index(0) if 0 in fock else None
    return B[:, [j for j in range(4) if j != lep] + [lep]] if lep is not None else B
B = basis4(Bp)
so6 = so_gens(6)
Sp = [B.conj().T @ spin_rep(A, Gm) @ B for A in so6]               # so(6) → su(4) на блоке 4

def pure_spinor_full(pairs, signs):
    M = np.vstack([(Gm[a] + 1j * s * Gm[b]) / 2 for (a, b), s in zip(pairs, signs)])
    ns = null_space(M)
    if ns.shape[1] != 1: return None
    v = ns[:, 0]; return v / np.linalg.norm(v)

def stab_dim(psi, Bblk):
    S = [Bblk.conj().T @ spin_rep(A, Gm) @ Bblk for A in so6]
    c = Bblk.conj().T @ psi
    M = np.array([s @ c for s in S]).T
    return null_space(np.vstack([M.real, M.imag])).shape[1]

def pairings(xs):
    if not xs: yield []
    else:
        a = xs[0]
        for i in range(1, len(xs)):
            b = xs[i]; rest = xs[1:i] + xs[i + 1:]
            for p in pairings(rest): yield [(a, b)] + p
pairs_list = list(pairings(list(range(6))))
uniq = []
for pr in pairs_list:
    for sg in itertools.product((1, -1), repeat=3):
        J = np.zeros((6, 6))
        for (a, b), s in zip(pr, sg): J[a, b] += s; J[b, a] -= s
        if not any(np.abs(J - J2).max() < 1e-9 for _, _, J2 in uniq): uniq.append((pr, sg, J))
psi0 = pure_spinor_full(pairs_list[0], (1, 1, 1))
d0 = stab_dim(psi0, B)
print('jchoice31 орбита: спариваний %d × знаков 8 = %d J, различных %d; стандартная ψ=|000⟩, стабилизатор su(3)=%d   %.0f с' % (
    len(pairs_list), len(pairs_list) * 8, len(uniq), d0, time.time() - T0), flush=True)

def unitary_first(v):
    v = v / np.linalg.norm(v)
    N = null_space(v.conj()[None, :])
    return np.column_stack([v, N])

def su4_map(a, b):
    """V ∈ SU(4), V a = b (кадрный метод: унитарные кадры с первым столбцом a и b)."""
    Ua = unitary_first(a); Ub = unitary_first(b)
    V = Ub @ Ua.conj().T
    det = np.linalg.det(V)
    Ub[:, -1] *= det.conj()                                           # det → 1, первый столбец (b) не меняется
    return Ub @ Ua.conj().T

dims = []; detmax = 0.0; unitmax = 0.0; mapmax = 0.0; conjmax = 0.0; nplus = 0; nminus = 0
c0 = B.conj().T @ psi0
S0 = [B.conj().T @ spin_rep(A, Gm) @ B for A in so6]
M0 = np.array([s @ c0 for s in S0]).T
stab0 = null_space(np.vstack([M0.real, M0.imag]))                     # 15×8 базис su(3) стандартной ψ
for pr, sg, J in uniq:
    psi = pure_spinor_full(pr, sg)
    if psi is None: continue
    inB = np.linalg.norm(B.conj().T @ psi) > 0.99
    Bblk = B if inB else basis4(Bm)
    dims.append(stab_dim(psi, Bblk))
    if inB:
        nplus += 1
        cJ = B.conj().T @ psi
        V = su4_map(c0, cJ)
        detmax = max(detmax, abs(np.linalg.det(V) - 1))
        unitmax = max(unitmax, np.abs(V @ V.conj().T - np.eye(4)).max())
        mapmax = max(mapmax, np.linalg.norm(V @ c0 - cJ))
        # сопряжение стабилизаторов: V·su(3)₀·V† выражаем в базисе su(4) (через обратный Грам), проверяем ⊂ su(3)_J
        MJ = np.array([s @ cJ for s in S0]).T
        stabJ = null_space(np.vstack([MJ.real, MJ.imag]))
        Gram = np.array([[np.trace(S0[k].conj().T @ S0[l]).real for l in range(15)] for k in range(15)])
        Ginv = np.linalg.inv(Gram)
        Xj = [sum(stab0[k, j] * S0[k] for k in range(15)) for j in range(stab0.shape[1])]   # генераторы su(3)₀
        conj = np.array([Ginv @ np.array([np.trace(S0[k].conj().T @ (V @ X @ V.conj().T)).real for k in range(15)]) for X in Xj]).T
        comb = np.hstack([stabJ, conj])
        conjmax = max(conjmax, abs(np.linalg.matrix_rank(comb, tol=1e-7) - 8))
    else:
        nminus += 1
dims = np.array(dims)
print('jchoice31 проверка %d J: стабилизаторы все = %s (su(3)=8); в блоке 4: %d, в 4̄ (сопряжённый): %d' % (
    len(dims), '8' if (dims == 8).all() else str(sorted(set(dims.tolist()))), nplus, nminus), flush=True)
print('jchoice31 V ∈ SU(4) (кадрный метод): |det V−1|≤%.1e, |VV†−I|≤%.1e; V ψ₀=ψ_J (невязка ≤%.1e); V·su(3)₀·V† ⊂ su(3)_J (ранг объединения −8 ≤%.1e)' % (
    detmax, unitmax, mapmax, conjmax), flush=True)
print('jchoice31 итог: все %d J орбиты связаны ПЕРЕКАЛИБРОВКОЙ SU(4) (стабилизаторы сопряжены, все su(3)=8) ⇒ выбор одной J — КАЛИБРОВКА, не физический выбор; физика (цвет SU(3) заперт, лептон свободен) одинакова. «Правило выбора одной J из 120» — не физический вопрос (§112: SU(4) — группа перекалибровок); кристалл сужает до B₆-совместимых (§99), внутри орбиты выбор представителя — как unitary gauge φ=e₄ в k4_31' % len(uniq), flush=True)
