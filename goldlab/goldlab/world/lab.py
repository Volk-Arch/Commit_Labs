"""ЛАБОРАТОРИЯ 1+1 (`Lab11`): мир11 из файла (world/store.py) + вставленные частицы (world/particle.py) → движение,
взаимодействие, тяготение темпом и излучение на цепочке 1+1 (журнал track31-doc §514).
Класс `Lab31` (срез 3+1) полностью удалён в G28 (§902): вся 3+1 физика перенесена на единый движок
`world/engine/ExchangeWorld` (марш) и прибор `instruments/resolvent.py` (антицепь K⁻², GPU)."""
import numpy as np
from goldlab.world import store, law
from goldlab.world.threads import order_op
from goldlab.world.mir import cheb, c_exp

# =====================================================================  1+1
class Lab11:
    def __init__(self, L=200.0, kmin=1):
        self.x, self.s, self.r, self.depth = store.chain(L); self.n = len(self.x); self.kmin = kmin; self._b = {}
        self.X2 = np.kron(self.x, [1, 1])
    # ---- частица: сорт → угол поворота θ (щель сетки с отношением масс кристалла) ----
    def H0(self, theta): return order_op(self.x[:, None], [0], np.where(self.depth >= self.kmin, theta, 0.0)).toarray()
    def bands(self, theta):
        key = round(float(theta), 12)
        if key not in self._b: e, W = np.linalg.eigh(self.H0(theta)); self._b[key] = (e, W, float(np.abs(e).min()))
        return self._b[key]
    def theta_for_gap(self, gap):
        lo, hi = 0.0, 1.5
        for _ in range(40):
            mid = (lo + hi) / 2; lo, hi = (mid, hi) if self.bands(mid)[2] < gap else (lo, mid)
        return (lo + hi) / 2
    def insert(self, particles, top=0.3):
        """вставить частицы: каждой — θ своего сорта (щели с отношениями масс кристалла, тяжёлому — top), пакет у места x с импульсом k (выше щели)."""
        from goldlab.world.particle import grid_masses
        gaps = grid_masses(particles, top); out = []
        for p, gp in zip(particles, gaps):
            th = self.theta_for_gap(gp); e, W, m = self.bands(th); out.append(dict(p=p, theta=th, e=e, W=W, m=m, f=self.packet(e, W, p.x, p.k, p.width)))
        return out
    def packet(self, e, W, x0, k0=0.0, w=6.0):
        g = np.exp(-(self.x - x0) ** 2 / (2 * w * w) + 1j * k0 * (self.x - x0)); P = W[:, e > 0]; f = P @ (P.conj().T @ np.kron(g, [1, 0])); return f / np.linalg.norm(f)
    # ---- две частицы ----
    def pair(self, a, b):
        psi = np.outer(a['f'], b['f'])
        if a['p'].sort == b['p'].sort and a['p'].anti == b['p'].anti: psi = psi + psi.T if a['p'].boson else psi - psi.T          # одинаковые: бозоны (свет) — симметрично, фермионы — антисимметрично
        return psi / np.linalg.norm(psi)
    def field(self, a, b, g):
        """электрическое поле пары — счёт (law.coulomb11) с зарядами из сортов."""
        return law.coulomb11(self.x, a['p'].charge, b['p'].charge, g)
    def step(self, psi, a, b, V, dt=1.0):
        """шаг без тяготения: ½ поля, каждая частица по своему оператору (точно в своём базисе), ½ поля."""
        h = np.exp(-0.5j * V * dt); psi = h * psi; c = a['W'].conj().T @ psi @ b['W'].conj(); c *= np.exp(-1j * (a['e'][:, None] + b['e'][None, :]) * dt)
        return h * (a['W'] @ c @ b['W'].T)
    def gravity_op(self, a, b, kappa, V=None):
        """оператор пары с тяготением: H = √N₁(H₁⊗1)√N₁ + √N₂(1⊗H₂)√N₂ + V; N — темп от массы другой частицы (её щель — энергия поворотов)."""
        N1, N2 = law.pair_rates11(self.x, a['m'], b['m'], kappa); S1, S2 = np.sqrt(N1), np.sqrt(N2); H1 = self.H0(a['theta']); H2 = self.H0(b['theta'])
        def mul(v): out = S1 * (H1 @ (S1 * v)) + S2 * ((S2 * v) @ H2.T); return out if V is None else out + V * v
        R = 1.05 * (max(np.abs(a['e']).max(), np.abs(b['e']).max()) * 2 * float(max(N1.max(), N2.max()))) + (0 if V is None else float(np.abs(V).max()))
        return mul, R
    def evolve_op(self, psi, mul, R, steps, dt=1.0, probe=None):
        c = c_exp(R, dt); out = []
        for _ in range(steps):
            if probe is not None: out.append(probe(psi))
            psi = cheb(mul, R, c, psi)
        return psi, out
    def run(self, psi, a, b, V, steps, dt=1.0, probe=None):
        out = []
        for _ in range(steps):
            if probe is not None: out.append(probe(psi))
            psi = self.step(psi, a, b, V, dt)
        return psi, out
    # ---- приборы, которыми смотрят на пару (только чтение) ----
    def separation(self, psi): return float((np.abs(psi) ** 2 * np.abs(self.X2[:, None] - self.X2[None, :])).sum())
    def positions(self, psi):
        w = np.abs(psi) ** 2; return float((w.sum(1) * self.X2).sum()), float((w.sum(0) * self.X2).sum())

    # ---- излучение: заряд в нити испускает свет (одно возбуждение: «электрон» и «электрон + свет») ----
    def emit(self, theta, g, X=None, i0=2, ts=None, ge=None):
        """электрон (положительные частоты, моря нет) связан нитью ½g·|x − X| с неподвижным противоположным зарядом в X, начинает в уровне i0 и может перейти ниже,
        выпустив свет вершиной (law.emission_vertex, g_e = √g). Свет — безмассовая амплитуда (θ = 0). Возвращает P(t) начального уровня, плотность света по местам,
        энергию света, доли по ветвям и золотое правило Γ = 2πΣ|M|²δ(ΔE − ω)."""
        x = self.x; X = x.mean() if X is None else X; ge = np.sqrt(g) if ge is None else ge; ts = np.linspace(0, 500, 51) if ts is None else ts
        e0, W0 = self.bands(theta)[:2]; Pp = W0[:, e0 > 0]; Ub = np.kron(0.5 * g * np.abs(x - X), [1, 1])
        ee, cb = np.linalg.eigh(np.diag(e0[e0 > 0]) + Pp.conj().T @ (Ub[:, None] * Pp)); We = Pp @ cb
        eg, Wg = self.bands(0.0)[:2]; pg = eg > 1e-9; eg, Wg = eg[pg], Wg[:, pg]; low = list(range(i0))
        M, chi = law.emission_vertex(We, i0, low, Wg, ge)
        D = np.concatenate([[ee[i0]], (ee[low][:, None] + eg[None, :]).ravel()]); H = np.diag(D).astype(complex); H[0, 1:] = np.conj(M.ravel()); H[1:, 0] = M.ravel()
        w, V = np.linalg.eigh(H); cc = V.conj().T[:, 0]; P = []; dens = []; Eph = []
        for t in ts:
            c = V @ (np.exp(-1j * w * t) * cc); P.append(abs(c[0]) ** 2); B = c[1:].reshape(len(low), -1)
            dens.append((abs(np.einsum('jk,ak->ja', B, chi)) ** 2).sum(0)); Eph.append(float((abs(B) ** 2 * eg[None, :]).sum() / max((abs(B) ** 2).sum(), 1e-30)))
        br = (abs(B) ** 2).sum(1); P = np.array(P); ok = (P > 0.05) & (ts > 0.12 * ts[-1]); G = -np.polyfit(ts[ok], np.log(P[ok]), 1)[0] if ok.sum() > 2 else np.nan
        A = np.abs(M) ** 2; Dl = ee[low][:, None] + eg[None, :]; eta = 0.01               # золотое правило через резольвенту: Γ = −2 Im Σ(E), Σ = Σ_k |M|²/(E − E_jk + iη), η — несколько шагов частот
        E1 = ee[i0] + (A / (ee[i0] - Dl + 1j * eta)).sum().real                            # уровень со своим (лэмбовским) сдвигом
        Gj = -2 * (A / (E1 - Dl + 1j * eta)).sum(1).imag
        return dict(ts=ts, P=P, dens=np.array(dens), Eph=np.array(Eph), branch=br / br.sum(), Gamma=G, golden=Gj, levels=ee[:i0 + 1], X=X, ge=ge)

def spectrum(C, top=np.pi, npts=6001):
    steps = len(C); win = np.hanning(2 * steps)[steps:]; om = np.linspace(0, top, npts)
    S = np.abs(np.exp(1j * np.outer(om, np.arange(steps))) @ (np.asarray(C) * win)); return om, S / S.max()

def peaks(om, S, lo, thr=0.05):
    return [om[i] for i in range(1, len(om) - 1) if S[i] > S[i - 1] and S[i] > S[i + 1] and S[i] > thr and om[i] > lo]
