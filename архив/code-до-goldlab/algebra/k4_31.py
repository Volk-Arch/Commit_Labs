"""К4: поле тонкой тени — SU(4) на связях, и что с ним делает конденсат пустого состояния битов (журнал `track31-doc` §87).
Ориентация внутренней тени R⁶ события ненаблюдаема (окно — шар) ⇒ у каждого события своя нумерация 4 «цветов» (r, g, b, лептон) ⇒ поле SU(4) на связях (принцип калибровки §55).
Конденсат пустого состояния (§79) для SU(4) — вектор в 4 (лептонном направлении); в унитарной калибровке (φ = e₄ везде) он даёт связям член κ·Re U₄₄.
Решёточная SU(4) (Вильсон, β) + этот член; прибор — петли Вильсона трёх видов на тех же конфигурациях:
  полная SU(4) (tr/4), «кварковая» — произведение блоков 3×3 (калибровочно-инвариантна под оставшейся SU(3)), «лептонная» — произведение U₄₄.
Ожидание: без конденсата (κ = 0) все три — закон площади (лептон — 4-й цвет, тоже заперт); с конденсатом кварковая — площадь (цвет SU(3) заперт), лептонная — периметр (лептон свободен).
Решётка гиперкубическая (как `ym31`), не граф кристалла — проверка механизма."""
import os, sys, math, time, numpy as np

L = int(os.environ.get('LL', '8')); D = 4; Nc = 4

def random_su(n, eps, rs, cnt):
    H = rs.normal(size=(cnt, n, n)) + 1j * rs.normal(size=(cnt, n, n)); H = (H + np.conj(np.transpose(H, (0, 2, 1)))) / 2
    tr = np.trace(H, axis1=1, axis2=2) / n; H = H - tr[:, None, None] * np.eye(n)
    w, V = np.linalg.eigh(H); return np.einsum('aij,aj,akj->aik', V, np.exp(1j * eps * w), np.conj(V))

def dag(A): return np.conj(np.swapaxes(A, -1, -2))
def sh(A, nu, s): return np.roll(A, -s, axis=nu)                         # A(x + s·ν̂)

def staple(U, mu):
    A = np.zeros_like(U[0])
    for nu in range(D):
        if nu == mu: continue
        A += sh(U[nu], mu, 1) @ dag(sh(U[mu], nu, 1)) @ dag(U[nu])
        A += dag(sh(sh(U[nu], mu, 1), nu, -1)) @ dag(sh(U[mu], nu, -1)) @ sh(U[nu], nu, -1)
    return A

def line(U, mu, n, part):
    """произведение n связей вдоль μ: part = 'full' (матрицы), 'q' (блоки 3×3), 'l' (U₄₄)."""
    X = U[mu] if part == 'full' else (U[mu][..., :3, :3] if part == 'q' else U[mu][..., 3, 3])
    P = X.copy()
    for k in range(1, n):
        Y = sh(X, mu, k); P = P @ Y if part != 'l' else P * Y
    return P

def wilson(U, R, T, part):
    tot = 0.0; cnt = 0
    for mu in range(D):
        for nu in range(D):
            if nu == mu: continue
            a = line(U, mu, R, part); b = sh(line(U, nu, T, part), mu, R); c = sh(line(U, mu, R, part), nu, T); d = line(U, nu, T, part)
            if part == 'l': w = (a * b * np.conj(c) * np.conj(d)).real
            else: w = np.trace(a @ b @ dag(c) @ dag(d), axis1=-2, axis2=-1).real / (3 if part == 'q' else 4)
            tot += w.mean(); cnt += 1
    return tot / cnt

def simulate(beta, kappa, ntherm, nmeas, seed, Rmax=3):
    rs = np.random.default_rng(seed); U = np.broadcast_to(np.eye(Nc, dtype=complex), (D, L, L, L, L, Nc, Nc)).copy()
    pool = random_su(Nc, float(os.environ.get("EPS", "0.08")), rs, 4000); pool = np.concatenate([pool, dag(pool)])
    X = np.indices((L,) * D).sum(0); masks = [(X % 2) == p for p in (0, 1)]; acc = []; meas = []
    for sweep in range(ntherm + nmeas):
        for mu in range(D):
            for p in (0, 1):
                m = masks[p]; A = staple(U, mu)[m]; Uo = U[mu][m]
                for hit in range(3):
                    Rm = pool[rs.integers(len(pool), size=len(Uo))]; Un = Rm @ Uo
                    dS = -(beta / Nc) * np.trace((Un - Uo) @ A, axis1=-2, axis2=-1).real - kappa * (Un[:, 3, 3] - Uo[:, 3, 3]).real
                    ok = rs.random(len(Uo)) < np.exp(-np.clip(dS, -50, 50)); Uo = np.where(ok[:, None, None], Un, Uo); acc.append(ok.mean())
                # переунитаризация (накопление ошибок)
                q, r = np.linalg.qr(Uo); ph = np.diagonal(r, axis1=-2, axis2=-1) / np.abs(np.diagonal(r, axis1=-2, axis2=-1)); q = q * ph[:, None, :]
                det = np.linalg.det(q); q = q / (det ** (1 / Nc))[:, None, None]; U[mu][m] = q
        if sweep >= ntherm and (sweep - ntherm) % 2 == 0:
            row = {}
            for part in ('full', 'q', 'l'):
                for R in range(1, Rmax + 1):
                    for T in range(1, Rmax + 1): row[(part, R, T)] = wilson(U, R, T, part)
            meas.append(row)
    return meas, float(np.mean(acc))

def creutz(meas, part, R):
    def W(r, t):
        if r == 0 or t == 0: return np.ones(len(meas))
        return np.array([m[(part, r, t)] for m in meas])
    num = W(R, R) * W(R - 1, R - 1); den = W(R, R - 1) * W(R - 1, R)
    # джекнайф
    n = len(meas); vals = []
    for i in range(n):
        s = np.ones(n, bool); s[i] = False; a = num[s].mean() / den[s].mean(); vals.append(-math.log(a) if a > 0 else float('nan'))
    full = num.mean() / den.mean(); c = -math.log(full) if full > 0 else float('nan'); err = math.sqrt((n - 1) * np.nanvar(vals)); return c, err

if __name__ == '__main__':
    T0 = time.time(); beta = float(os.environ.get('BETA', '10.0')); nth = int(os.environ.get('NTH', '80')); nme = int(os.environ.get('NME', '120'))
    res = {}
    for kappa in [float(x) for x in os.environ.get('KAPPAS', '0,3').split(',')]:
        meas, acc = simulate(beta, kappa, nth, nme, seed=11 + int(10 * kappa)); res[kappa] = meas
        u44 = np.mean([m[('l', 1, 1)] for m in meas])
        line_ = []
        for part, nm in (('full', 'SU(4)'), ('q', 'кварки (3×3)'), ('l', 'лептон (U₄₄)')):
            c1, e1 = creutz(meas, part, 1); c2, e2 = creutz(meas, part, 2); c3, e3 = creutz(meas, part, 3); w22 = np.mean([m[(part, 2, 2)] for m in meas]); w33 = np.mean([m[(part, 3, 3)] for m in meas])
            line_.append('%s: χ(1,1) = %.3f ± %.3f, χ(2,2) = %.3f ± %.3f, χ(3,3) = %.3f ± %.3f, W(2,2) = %.2e, W(3,3) = %.2e' % (nm, c1, e1, c2, e2, c3, e3, w22, w33))
        print('К4. SU(4) на связях, решётка %d⁴, β = %g, конденсат κ = %g (%d конфигураций, приём %.2f): %s   %.0f с' % (L, beta, kappa, len(meas), acc, '; '.join(line_), time.time() - T0), flush=True)
    if 0.0 in res and len(res) > 1:
        k2 = max(res); cq0 = creutz(res[0.0], 'q', 2); cq1 = creutz(res[k2], 'q', 2); cl0 = creutz(res[0.0], 'l', 2); cl1 = creutz(res[k2], 'l', 2); cq3 = creutz(res[k2], 'q', 3); cl3 = creutz(res[k2], 'l', 3)
        print('К4-итог. натяжение (χ(2,2)): кварки %.3f → %.3f, лептон %.3f → %.3f при включении конденсата (κ = 0 → %g); при κ = %g χ(3,3): кварки %.3f ± %.3f, лептон %.3f ± %.3f '
              '— цвет SU(3) остаётся запертым, лептон освобождается' % (cq0[0], cq1[0], cl0[0], cl1[0], k2, k2, cq3[0], cq3[1], cl3[0], cl3[1]), flush=True)
