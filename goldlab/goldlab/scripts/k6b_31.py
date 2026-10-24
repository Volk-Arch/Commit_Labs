"""К6б: кто образует пару пустых состояний и на каком масштабе; и что связывает масштаб окна с кристаллом (журнал `track31-doc` §88).
К6б-1. Сила притяжения калибровочного обмена в канале пары ψψ: ΔC = C₂(ψ) + C₂(ψ) − C₂(пара) (> 0 — притяжение, «самый притягивающий канал»). Считается на спиноре тени R¹⁰
        (16 = биты) для SO(10) (над масштабом окна) и для Пати — Салама (ниже), генераторы нормированы одинаково (след по 16). Каналы одного поколения: 16⊗16 симметр. = 10 + 126.
К6б-2. Если калибровка пару не собирает — нужен контактный «БКШ»-механизм: слабое притяжение λ на масштабе окна даёт пару на M_R = M_G·e^{−1/λ}; какое λ нужно (числа К5б).
К6б-3. Масштаб окна и кристалл: (а) гипотеза «шаг кристалла = 1/M_G» — длина шага и проверка «гравитация наведена полями на этом масштабе» (Сахаров: M_P² ~ N·M_G²/12π);
        (б) прибор следствия: срок жизни протона τ ≈ M_X⁴/(α_G² m_p⁵) (порядок; адронный множитель не считается)."""
import os, sys, math, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from worldgen31 import gammas, spin_rep, so_gens, chiral_P

def casimir(gens, P):
    return -sum((P.conj().T @ g @ P) @ (P.conj().T @ g @ P) for g in gens)

if __name__ == '__main__':
    Gm, m = gammas(10); so = so_gens(10); Sp = [spin_rep(A, Gm) for A in so]; Pp, _ = chiral_P(Gm)
    # чётная половина (вещество) — та, где лежит |00000⟩
    vac = np.zeros(32, complex); vac[0] = 1; P16 = Pp if np.linalg.norm(Pp.conj().T @ vac) > 0.5 else _
    S16 = [P16.conj().T @ S @ P16 for S in Sp]; ref = np.trace(S16[0] @ S16[0]).real
    def norm(gs): return [g * math.sqrt(ref / np.trace(g @ g).real) for g in gs]
    idx = {}
    for k, A in enumerate(so):
        i, j = np.argwhere(A > 0)[0]; idx[(i, j)] = k
    def comb(p, q, s): return (Sp[idx[p]] + s * Sp[idx[q]])
    L = norm([P16.conj().T @ comb((0, 1), (2, 3), 1) @ P16, P16.conj().T @ comb((0, 2), (1, 3), -1) @ P16, P16.conj().T @ comb((0, 3), (1, 2), 1) @ P16])
    R = norm([P16.conj().T @ comb((0, 1), (2, 3), -1) @ P16, P16.conj().T @ comb((0, 2), (1, 3), 1) @ P16, P16.conj().T @ comb((0, 3), (1, 2), -1) @ P16])
    # какая SU(2) сохраняет число слабых битов (левая: её дублеты — Q и L)
    Nw = np.diag([float(((k >> 4) & 1) + ((k >> 3) & 1)) for k in range(32)]); Nw16 = P16.conj().T @ Nw @ P16
    if max(np.abs(g @ Nw16 - Nw16 @ g).max() for g in R) < 1e-9: L, R = R, L
    U4 = norm([S16[idx[(i, j)]] for i in range(4, 10) for j in range(i + 1, 10)])
    def pairC(gs):
        I = np.eye(16); return -sum((np.kron(g, I) + np.kron(I, g)) @ (np.kron(g, I) + np.kron(I, g)) for g in gs)
    def single(gs): return np.real(np.linalg.eigvalsh(-sum(g @ g for g in gs)))[0]
    # симметричная часть 16⊗16 (один вид фермиона, лоренцев скаляр ψψ антисимметричен по спинору ⇒ внутренняя часть симметрична)
    Swap = np.zeros((256, 256))
    for a in range(16):
        for b in range(16): Swap[a * 16 + b, b * 16 + a] = 1
    Psym = np.linalg.eigh((np.eye(256) + Swap) / 2)[1][:, -136:]; Pas = np.linalg.eigh((np.eye(256) - Swap) / 2)[1][:, -120:]
    C10 = pairC(S16); c16 = single(S16)
    def spectrum(C, Pr):
        ev = np.round(np.linalg.eigvalsh(Pr.T @ C @ Pr), 6); out = {}
        for e in np.unique(ev): out[float(e)] = int((ev == e).sum())
        return out
    sym = spectrum(C10, Psym); asym = spectrum(C10, Pas)
    print('К6б-1а. SO(10) (над масштабом окна), C₂(16) = %.3f; пары одного поколения (симметричные): %s; антисимметричные (нужны два поколения): %s'
          % (c16, ', '.join('размерность %d: ΔC = %+.3f' % (n, 2 * c16 - e) for e, n in sym.items()), ', '.join('размерность %d: ΔC = %+.3f' % (n, 2 * c16 - e) for e, n in asym.items())), flush=True)
    # пара пустых состояний |0⟩|0⟩ и бидублетный канал — под Пати — Саламом
    i0 = [k for k in range(16) if abs(P16[0, k]) > 0.5][0] if False else int(np.argmax(np.abs(P16.conj().T @ vac)))
    e0 = np.zeros(16, complex); e0[i0] = 1; pair0 = np.kron(e0, e0)
    def dC(gs, state):                                                   # ΔC = ⟨C⊗1 + 1⊗C − C_пары⟩ = 2⟨Σ g⊗g⟩ (составляющие могут лежать в разных представлениях подгруппы)
        state = state / np.linalg.norm(state); return float(np.real(2 * sum(np.vdot(state, np.kron(g, g) @ state) for g in gs)))
    d4, dL, dR = dC(U4, pair0), dC(L, pair0), dC(R, pair0); d10 = dC(S16, pair0)
    # синглет SU(4) в паре 4 ⊗ 4̄ (бидублет (1,2,2)): собственный вектор полной пары Казимиров PS с минимальным C₂(SU(4)) на симметричной части
    CPS4 = Psym.T @ pairC(U4) @ Psym; w, V = np.linalg.eigh(CPS4); vb = Psym @ V[:, 0]
    b4, bL, bR = dC(U4, vb), dC(L, vb), dC(R, vb); b10 = dC(S16, vb)
    print('К6б-1б. канал «пара пустых состояний» ν^c ν^c (10̄, 1, 3): ΔC по SU(4) %+.3f, SU(2)_L %+.3f, SU(2)_R %+.3f (все бозоны SO(10) вместе: %+.3f); канал бидублета (1, 2, 2) (синглет SU(4)): '
          'SU(4) %+.3f, SU(2)_L %+.3f, SU(2)_R %+.3f (SO(10): %+.3f) ⇒ калибровочный обмен пару пустых состояний отталкивает и ниже, и выше масштаба окна (126: ΔC < 0), '
          'а самый притягивающий канал — 10 = (6,1,1) + (1,2,2), т. е. бидублет (канал хиггса/тени x*, §70)' % (d4, dL, dR, d10, b4, bL, bR, b10), flush=True)
    MG, MR = 7.95e15, 1.43e11; lam = 1 / math.log(MG / MR)
    print('К6б-2. значит пару собирает не калибровка: нужен контактный механизм. БКШ-оценка: M_R = M_G·e^{−1/λ} ⇒ λ = 1/ln(M_G/M_R) = %.3f (слабое притяжение на масштабе окна, естественно); '
          'вариант «у порога» (НДЛ) требовал бы подстройки (M_R/M_G)² = %.1e — неестественно ⇒ правило: на масштабе окна есть контактное притяжение λ ≈ 0.09 в канале ν^c ν^c; его источник — открыт' % (lam, (MR / MG) ** 2), flush=True)
    hbarc = 1.97327e-16; MP = 1.22089e19; a = hbarc / MG; lP = 1.616e-35; Nneed = 12 * math.pi * (MP / MG) ** 2
    print('К6б-3а. гипотеза «шаг кристалла = 1/M_G»: ā = %.2e м = %.0f планковских длин; гравитация, наведённая полями на этом масштабе (Сахаров, M_P² ~ N·M_G²/12π), потребовала бы N ~ %.1e полей '
          '(в теории ~10²) ⇒ либо G — отдельное число мира, либо шаг кристалла ближе к планковскому, а M_G — производный масштаб' % (a, a / lP, Nneed), flush=True)
    mp = 0.938272; aG = 1 / 45.1; tau = MG ** 4 / (aG ** 2 * mp ** 5) * 6.582e-25 / 3.156e7
    print('К6б-3б. срок жизни протона (порядок, p → e⁺π⁰, без адронного множителя): τ ~ M_G⁴/(α_G² m_p⁵) = %.1e лет при M_G = %.1e ГэВ (пороги К5б: 6–11·10¹⁵ ⇒ τ ~ %.0e…%.0e лет); '
          'граница Super-K 2.4·10³⁴ лет, чувствительность Hyper-K ~10³⁵ — проверяемо' % (tau, MG, tau * (6e15 / MG) ** 4, tau * (11e15 / MG) ** 4), flush=True)
