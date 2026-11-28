"""ЯНГ — МИЛЛС SU(3) НА РЕШЁТКЕ СЧЁТА — известная физика, взята готовой (действие Вильсона, тепловая баня Кабиббо — Маринари; перенесено из архива instruments31, §514).
Связи U_μ(x) ∈ SU(3) на рёбрах решётки счёта (3 оси среза + ось слоёв), S = β Σ (1 − ⅓ Re tr U_□). Порядок задаёт только решётку."""
import numpy as np

def ym_cold(L):
    return np.broadcast_to(np.eye(3, dtype=complex), (4, L, L, L, L, 3, 3)).copy()

def _dag(A, xp=np): return xp.conj(xp.swapaxes(A, -1, -2))

def ym_staples(U, mu):
    """сумма скобок A_μ(x): Re tr(U_μ(x) A) — локальное действие связи."""
    A = np.zeros_like(U[0])
    for nu in range(4):
        if nu == mu: continue
        Un_xmu = np.roll(U[nu], -1, axis=mu); Um_xnu = np.roll(U[mu], -1, axis=nu)
        A += Un_xmu @ _dag(Um_xnu) @ _dag(U[nu])
        Un_b = np.roll(Un_xmu, 1, axis=nu); Um_b = np.roll(U[mu], 1, axis=nu); Un_bb = np.roll(U[nu], 1, axis=nu)
        A += _dag(Un_b) @ _dag(Um_b) @ Un_bb
    return A

def _kp_sample(a, rng, xp=np):
    """Кеннеди — Пендлтон: x₀ с плотностью √(1 − x₀²) e^{a x₀} (векторно, отбор по маске).
    При a→0 плотность → √(1 − x₀²) (равномерно на сфере): KP-отбор при малом a не принимает никогда (d ~ 1/a) —
    для a < 1e-8 точный отбор полукруга (разница с истинным распределением O(a) < 1e-8). Нужно на графе кристалла,
    где скобка — сумма многих ромбов и может сокращаться до нуля (§746). xp=numpy/cupy (§846); rng — соответствующий Generator."""
    x0 = xp.empty_like(a); todo = xp.ones(a.shape, bool)
    small = a < 1e-8
    if small.any():
        idx = xp.flatnonzero(small)
        while len(idx):
            x = rng.uniform(-1, 1, len(idx)); acc = rng.random(len(idx)) < xp.sqrt(xp.maximum(1 - x * x, 0))
            x0[idx[acc]] = x[acc]; idx = idx[~acc]
        todo[small] = False
    while todo.any():
        n = int(todo.sum()); r1, r2, r3, r4 = rng.random((4, n)); aa = a[todo]
        d = -(xp.log(r1) + xp.cos(2 * xp.pi * r2) ** 2 * xp.log(r3)) / aa
        ok = r4 ** 2 <= 1 - d / 2; idx = xp.flatnonzero(todo)
        x0[idx[ok]] = 1 - d[ok]; todo[idx[ok]] = False
    return x0

def _su2_random(x0, rng, xp=np):
    n = x0.shape; v = rng.standard_normal(size=n + (3,)); v /= xp.linalg.norm(v, axis=-1, keepdims=True); r = xp.sqrt(xp.maximum(1 - x0 ** 2, 0))[..., None] * v
    return x0, r

def _cm_link(Uu, A, beta, rng, xp=np):
    """одно обновление связей Uu (n×3×3) тепловой ванной Кабиббо — Маринари при заданных скобках A (три подгруппы SU(2), Кеннеди — Пендлтон).
    xp=numpy/cupy (§846), dtype наследуется от Uu (complex128/complex64); rng — соответствующий Generator."""
    dt = Uu.dtype
    for (i, j) in ((0, 1), (0, 2), (1, 2)):
        Wm = Uu @ A; w11, w12, w21, w22 = Wm[:, i, i], Wm[:, i, j], Wm[:, j, i], Wm[:, j, j]
        a0 = 0.5 * (w11 + w22).real; a3 = 0.5 * (w11 - w22).imag; a2 = 0.5 * (w12 - w21).real; a1 = 0.5 * (w12 + w21).imag
        k = xp.sqrt(a0 ** 2 + a1 ** 2 + a2 ** 2 + a3 ** 2)
        tiny = k < 1e-12; k = xp.maximum(k, 1e-12)
        V = xp.stack([a0, a1, a2, a3], -1) / k[:, None]                                     # V = v0 + i v·σ
        V[tiny] = [1.0, 0.0, 0.0, 0.0]                                                      # скоба 0: распределение равномерно, V — единичный (иначе R=0 и связь вырождается)
        x0 = _kp_sample(2 * beta / 3 * k, rng, xp); x0, xv = _su2_random(x0, rng, xp)
        X = xp.concatenate([x0[:, None], xv], -1)                                          # X = R V ⇒ R = X V†
        x0_, x1, x2, x3 = X.T; v0, v1, v2, v3 = V.T                                        # кватернионное умножение X ∘ V†  (V† = v0 − i v·σ)
        r0 = x0_ * v0 + x1 * v1 + x2 * v2 + x3 * v3
        r1 = -x0_ * v1 + x1 * v0 - (x2 * v3 - x3 * v2); r2 = -x0_ * v2 + x2 * v0 - (x3 * v1 - x1 * v3); r3 = -x0_ * v3 + x3 * v0 - (x1 * v2 - x2 * v1)
        R2 = xp.empty((len(r0), 2, 2), dt)
        R2[:, 0, 0] = r0 + 1j * r3; R2[:, 0, 1] = r2 + 1j * r1; R2[:, 1, 0] = -r2 + 1j * r1; R2[:, 1, 1] = r0 - 1j * r3
        R3 = xp.broadcast_to(xp.eye(3, dtype=dt), (len(r0), 3, 3)).copy(); R3[:, i, i] = R2[:, 0, 0]; R3[:, i, j] = R2[:, 0, 1]; R3[:, j, i] = R2[:, 1, 0]; R3[:, j, j] = R2[:, 1, 1]
        Uu = R3 @ Uu
    return Uu

def ym_heatbath(U, beta, rng, freeze_even=None):
    """один проход тепловой ванны Кабиббо — Маринари (три подгруппы SU(2)), шахматно по чётности узлов.
    freeze_even = ось слоёв: пространственные связи на чётных слоях не трогаются (границы слоёв для многоуровневого чтения)."""
    L = U.shape[1]; idx = np.indices((L,) * 4); g = idx.sum(0) % 2
    for mu in range(4):
        for par in (0, 1):
            msk = g == par
            if freeze_even is not None and mu != freeze_even: msk = msk & (idx[freeze_even] % 2 == 1)
            A = ym_staples(U, mu)[msk]
            U[mu][msk] = _cm_link(U[mu][msk], A, beta, rng)
    return U

def ym_multihit(U, beta, rng, nhit=10, t_axis=3):
    """[прибор чтения] каждая связь по оси слоёв заменена средним по своему условному распределению (скобки — из остальных связей, фиксированы):
    nhit шагов тепловой ванны от текущего значения, среднее. Для петель, где временные линии не соседи (R ≥ 2; барион — √2R), ⟨W⟩ не меняется, шум — падает
    (Паризи — Петронцио — Рапуано). Возвращает U с заменённой осью слоёв (не унитарные матрицы)."""
    A = ym_staples(U, t_axis).reshape(-1, 3, 3); Uu = U[t_axis].reshape(-1, 3, 3).copy(); S = np.zeros_like(Uu)
    for _ in range(nhit): Uu = _cm_link(Uu, A, beta, rng); S += Uu
    V = U.copy(); V[t_axis] = (S / nhit).reshape(U[t_axis].shape); return V

def ym_multilevel(U, beta, rng, Rs, n_inner=40, stride=2, t_axis=3, nape=12, alpha=0.5, nhit=0):
    """[прибор чтения] многоуровневое чтение петель (Люшер — Вайс): мир разбит на слои толщины 2 по оси слоёв; пространственные связи на чётных слоях —
    границы (фиксированы), внутри слоёв — n_inner проходов тепловой ванны; при фиксированных границах слои независимы ⇒ среднее произведения временных
    линий по слою (тензор: барион — T₁⊗T₂⊗T₃, 27×27; пара — T̄₁⊗T₂, 9×9) усредняется внутри слоя, потом слои перемножаются. Шум падает экспоненциально по T.
    Концы — сглаженные пространственные линии на границах (APE, только пространственные скобки). Узлы-соединения — подрешётка с шагом stride.
    nhit > 0: внутри слоя временные связи ещё и усреднены по окружению (multihit; линии не соседи при R ≥ 2).
    Возвращает W3[R, n], Wq[R, n] для T = 2n (n = 1 … L/2 − 1), средние по узлам и слоям-началам."""
    assert t_axis == 3
    L = U.shape[1]; ns = L // 2; Us = ym_smear(U, nape, alpha); sl = slice(0, L, stride); nj = (L // stride) ** 3
    E27 = np.zeros(27, complex)
    for a in range(3):
        for b in range(3):
            for c in range(3):
                E27[9 * a + 3 * b + c] = {(0, 1, 2): 1, (1, 2, 0): 1, (2, 0, 1): 1, (0, 2, 1): -1, (2, 1, 0): -1, (1, 0, 2): -1}.get((a, b, c), 0)
    I3 = np.broadcast_to(np.eye(3, dtype=complex), U[0].shape)
    Sl = {ax: [I3.copy()] for ax in range(3)}                                                # пространственные линии из каждого узла длины R
    for ax in range(3):
        for R in range(1, max(Rs) + 1): Sl[ax].append(Sl[ax][-1] @ np.roll(Us[ax], -(R - 1), axis=ax))
    def J(A): return A[sl, sl, sl][..., 0::2, :, :].reshape(nj, ns, 3, 3)                      # узлы-соединения × слои-границы (чётные t)
    lB, rB, lQ, rQ = {}, {}, {}, {}
    for R in Rs:
        S = [J(Sl[ax][R]) for ax in range(3)]                                                   # [nj, ns, 3, 3]: линия на границе 2s
        K = np.einsum('...ad,...be,...cf->...abcdef', S[0], S[1], S[2]).reshape(nj, ns, 27, 27)
        lB[R] = np.einsum('i,...ij->...j', E27, K); rB[R] = np.einsum('i,...ij->...j', E27, K.conj())
        lQ[R] = [J(Sl[ax][R]).reshape(nj, ns, 9) for ax in range(3)]; rQ[R] = [J(Sl[ax][R]).conj().reshape(nj, ns, 9) for ax in range(3)]
    accB = {R: np.zeros((nj, ns, 27, 27), complex) for R in Rs}; accQ = {R: np.zeros((3, nj, ns, 9, 9), complex) for R in Rs}
    V = U.copy()
    for k in range(n_inner):
        V = ym_heatbath(V, beta, rng, freeze_even=t_axis); Vt = ym_multihit(V, beta, rng, nhit)[3] if nhit > 0 else V[3]   # nhit: временные связи — среднее по окружению
        tau = Vt[..., 0::2, :, :] @ Vt[..., 1::2, :, :]                                     # [L, L, L, ns, 3, 3]: две временные связи слоя s
        for R in Rs:
            Tq = [np.roll(tau, -R, axis=ax)[sl, sl, sl].reshape(nj, ns, 3, 3) for ax in range(3)]
            accB[R] += np.einsum('...ad,...be,...cf->...abcdef', Tq[0], Tq[1], Tq[2]).reshape(nj, ns, 27, 27)
            T0 = tau[sl, sl, sl].reshape(nj, ns, 3, 3).conj()
            for ax in range(3): accQ[R][ax] += np.einsum('...ad,...bc->...abdc', T0, Tq[ax]).reshape(nj, ns, 9, 9)
    W3 = np.full((max(Rs) + 1, ns), np.nan); Wq = np.full((max(Rs) + 1, ns), np.nan)
    for R in Rs:
        TB = accB[R] / n_inner; TQ = accQ[R] / n_inner
        for n in range(1, ns):
            vb, vq = 0.0, 0.0
            for s0 in range(ns):
                P = TB[:, s0]; Q = TQ[:, :, s0]
                for j in range(1, n): P = P @ TB[:, (s0 + j) % ns]; Q = Q @ TQ[:, :, (s0 + j) % ns]
                s1 = (s0 + n) % ns
                vb += np.einsum('ni,nij,nj->', lB[R][:, s0], P, rB[R][:, s1]).real / 6 / nj
                vq += sum(np.einsum('ni,nij,nj->', lQ[R][ax][:, s0], Q[ax], rQ[R][ax][:, s1]).real for ax in range(3)) / 3 / 3 / nj
            W3[R, n] = vb / ns; Wq[R, n] = vq / ns
    return W3, Wq

def ym_reunit(U, xp=np):
    Q, Rr = xp.linalg.qr(U); d = xp.diagonal(Rr, axis1=-2, axis2=-1); Q = Q * (d / xp.abs(d))[..., None, :]
    det = xp.linalg.det(Q); return Q / det[..., None, None] ** (1 / 3)

def ym_plaquette(U):
    s = 0.0; c = 0
    for mu in range(4):
        for nu in range(mu + 1, 4):
            P = U[mu] @ np.roll(U[nu], -1, axis=mu) @ _dag(np.roll(U[mu], -1, axis=nu)) @ _dag(U[nu]); s += np.trace(P, axis1=-2, axis2=-1).real.mean() / 3; c += 1
    return s / c

def ym_wilson(U, Rmax, Tmax, t_axis=3):
    """петли Вильсона W(R, T): R — вдоль осей среза, T — вдоль оси слоёв; среднее по узлам и трём осям."""
    W = np.zeros((Rmax + 1, Tmax + 1)); 
    for ax in [a for a in range(4) if a != t_axis]:
        Ls = [np.broadcast_to(np.eye(3, dtype=complex), U[0].shape).copy()]                        # линия по ax длины R из каждого узла
        for R in range(1, Rmax + 1): Ls.append(Ls[-1] @ np.roll(U[ax], -(R - 1), axis=ax))
        Lt = [np.broadcast_to(np.eye(3, dtype=complex), U[0].shape).copy()]
        for T in range(1, Tmax + 1): Lt.append(Lt[-1] @ np.roll(U[t_axis], -(T - 1), axis=t_axis))
        for R in range(1, Rmax + 1):
            for T in range(1, Tmax + 1):
                P = Ls[R] @ np.roll(Lt[T], -R, axis=ax) @ _dag(np.roll(Ls[R], -T, axis=t_axis)) @ _dag(Lt[T])
                W[R, T] += np.trace(P, axis1=-2, axis2=-1).real.mean() / 3 / 3
    return W

def ym_smear(U, n=10, alpha=0.5, t_axis=3):
    """сглаживание пространственных связей (APE) для чтения петель — только прибор чтения; связи по оси слоёв не трогаются."""
    Us = U.copy()
    for _ in range(n):
        new = Us.copy()
        for mu in range(4):
            if mu == t_axis: continue
            S = np.zeros_like(Us[mu])
            for nu in range(4):
                if nu in (mu, t_axis): continue
                S += np.roll(Us[nu], 0, axis=0) @ np.roll(Us[mu], -1, axis=nu) @ _dag(np.roll(Us[nu], -1, axis=mu))
                S += _dag(np.roll(Us[nu], 1, axis=nu)) @ np.roll(Us[mu], 1, axis=nu) @ np.roll(np.roll(Us[nu], 1, axis=nu), -1, axis=mu)
            new[mu] = ym_reunit((1 - alpha) * Us[mu] + alpha / 4 * S)
        Us = new
    return Us

# =============================== [эталон] — только сверка ===============================
AIRY1 = 2.33811          # первый нуль Ai: мезон E = (σ²/2μ)^{1/3}·2.33811
HE_EXACT = -2.903724     # гелий, бесконечная масса ядра
H2_E14 = -1.174475       # H₂, R = 1.4011 (Пахуцкий 2010)
H2_DE = 0.174475
BETHE_1S, BETHE_2S = 2.984129, 2.811770
YM_PLAQ = {5.7: 0.5491, 6.0: 0.5937}       # решёточная КХД (чистая SU(3), бесконечный объём): ⟨P⟩
YM_SIGMA = {5.7: 0.159, 6.0: 0.0476}      # σa² (Баллы, Хюбер; Неккер — Зоммер), порядок величины

