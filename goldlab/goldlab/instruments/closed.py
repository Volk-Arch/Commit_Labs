"""ЗАМКНУТАЯ СИСТЕМА «МИР + ТЕНЬ» НА КРИСТАЛЛЕ (1+1 и 3+1 — dim = 4, одно правило) — квант на звеньях порядка без отбора и без вакуума (журнал `bell-chain-doc` шаги 11–20, канон 10).
Мир — то же правило ядра (world.core.crystal, ромб |t| + |x| ≤ L, центр окна — 0, поэтому мир зеркален x → −x). Амплитуда живёт на звеньях
(связях порядка: i ≺ j без событий между). Событие — переход без потерь на всех своих ногах: ядро K_ji = exp(−(d_out_j · d_in_i)/m₀), · — произведение
Минковского векторов ног (не меняется ни бустом, ни зеркалом), событие = ближайшая к K изометрия (полярное разложение). Лишние входы или выходы
(их в мире поровну) — в резервуар тени: |v_in|² − |v_out|² уходит туда, полная норма «мир + тень» сохраняется точно. Скрытых ног нет (шаг 19).
Динамика вещественна; комплексность — только от поля закрученного среза (тест Renou)."""
import math, numpy as np
from goldlab.world.core import crystal, r_for_density, TAU
from goldlab.world.order import causal

ST = math.sqrt(TAU); ETA0 = math.acosh(TAU)
G = np.array([[TAU, ST], [ST, TAU]])                          # золотой буст в мире (t, x) — переводит кристалл в себя
GS = np.array([[-1 / TAU, 1 / ST], [-1 / ST, -1 / TAU]])      # он же в тени: поворот на 128.17°
P = np.diag([1.0, -1.0])                                      # зеркало x → −x (в мире и в тени)

def mink(a, b): return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)

def frame(X, b):
    """координаты в системе, где ось с быстротой b (буст вдоль x) вертикальна; поперечные оси — как были."""
    c, s = math.cosh(b), math.sinh(b); return np.c_[c * X[:, 0] - s * X[:, 1], -s * X[:, 0] + c * X[:, 1], X[:, 2:]]

def along_x(M, dim):
    """движение (t, x) — буст или зеркало — в мире dim измерений: остальные оси не трогает (кристалл 3+1 — те же оси, шар тени общий)."""
    E = np.eye(dim); E[:2, :2] = M; return E

class Closed:
    def __init__(self, rho=4.0, L=24.0, m0=2.0, tol=1e-9, dim=2, wt=None):
        """wt — смотреть только в слое |y|, |z| ≤ wt (3+1: длинный по t, x мир в памяти; кристалл и правило те же)."""
        box = [(-L, L)] * 2 + [(-(wt if wt else L), wt if wt else L)] * (dim - 2)
        X, W = crystal(box, r_for_density(rho, dim), shadow=True); keep = np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= L
        X, W = X[keep], W[keep]; o = np.lexsort(tuple(X[:, i] for i in range(X.shape[1] - 1, -1, -1))); self.X, self.W = X[o], W[o]; n = self.n = len(self.X)
        R = self.R = causal(self.X); Rf = R.astype(np.float32); Lk = R & ((Rf @ Rf) == 0)                       # звенья — связи порядка
        I, J = np.nonzero(Lk); self.edges = list(zip(I.tolist(), J.tolist())); self.E = len(self.edges); self.d = self.X[J] - self.X[I]
        self.m0 = m0; self.f = np.ones(self.E); self.key = {tuple(np.round(np.r_[self.X[k], self.W[k]], 9)): k for k in range(n)}
        ein = [[] for _ in range(n)]; eout = [[] for _ in range(n)]
        for e, (a, b) in enumerate(self.edges): eout[a].append(e); ein[b].append(e)
        self.outl = [[self.edges[e][1] for e in eout[k]] for k in range(n)]; self.legs = []
        for k in range(n):
            li, lo = np.array(ein[k], int), np.array(eout[k], int)
            if len(li) and len(lo):
                A, s, Bt = np.linalg.svd(np.exp(-mink(self.d[lo][:, None, :], self.d[li][None, :, :]) / m0), full_matrices=False); kp = s > tol * s.max()
                Vm = A[:, kp] @ Bt[kp]                                                # частичная изометрия; вырожденное — в резервуар
            else: Vm = np.zeros((len(lo), len(li)))
            self.legs.append((li, lo, Vm))
        self.dim = dim; Pd = along_x(P, dim); self.Pimg = np.array([self.img(k, Pd, Pd) for k in range(n)])       # зеркало x → −x

    def img(self, k, M, Ms):
        """событие-образ k при движении кристалла (M в мире, Ms в тени); −1 — образа нет в ромбе."""
        return self.key.get(tuple(np.round(np.r_[M @ self.X[k], Ms @ self.W[k]], 9)), -1)

    def run(self, inj, record=None, slices=None):
        """inj: {событие: амплитуды} — излучаются в симметричную моду выходов. record — где снять ⟨s|v_in⟩; slices — времена, где считать норму «мир + тень»."""
        ncol = len(next(iter(inj.values()))); amp = np.zeros((self.E, ncol), complex); rec = {}; res = np.zeros((self.n, ncol))
        for k in range(self.n):                                                     # события уже по времени
            li, lo, Vm = self.legs[k]; vin = amp[li] if len(li) else np.zeros((0, ncol), complex)
            if record is not None and k in record: rec[k] = vin.sum(0) / math.sqrt(max(len(li), 1))
            vout = Vm @ vin if len(li) and len(lo) else np.zeros((len(lo), ncol), complex)
            res[k] = (np.abs(vin) ** 2).sum(0) - (np.abs(vout) ** 2).sum(0)
            if k in inj and len(lo): vout = vout + np.outer(np.ones(len(lo)) / math.sqrt(len(lo)), inj[k])
            amp[lo] = vout * self.f[lo][:, None]
        out = (res, amp, rec)
        if slices is not None:
            ea = np.array([e[0] for e in self.edges]); eb = np.array([e[1] for e in self.edges]); X = self.X
            out += (np.array([(np.abs(amp[(X[ea, 0] < t) & (X[eb, 0] >= t)]) ** 2).sum(0) + res[X[:, 0] < t].sum(0) for t in slices]),)
        return out

    def backward(self, rec_events):
        """β[e, c]: амплитуда с ноги e до ⟨s|v_in⟩ в rec_events[c] (сопряжённый ход)."""
        col = {k: i for i, k in enumerate(rec_events)}; nc = len(rec_events); dt = complex if np.iscomplexobj(self.f) else float
        beta = np.zeros((self.E, nc), dt)
        for k in reversed(range(self.n)):
            li, lo, Vm = self.legs[k]
            if len(li):
                b = Vm.T @ beta[lo] if len(lo) else np.zeros((len(li), nc), dt)
                if k in col: b[:, col[k]] += 1 / math.sqrt(len(li))
                beta[li] = b * self.f[li][:, None]
        return beta, col

    def set_field(self, B):
        """однородное поле закрученного среза: фаза ноги a → b = (B/2)(t_a x_b − x_a t_b)."""
        a = np.array([e[0] for e in self.edges]); b = np.array([e[1] for e in self.edges]); X = self.X
        self.f = np.exp(1j * B / 2 * (X[a, 0] * X[b, 1] - X[a, 1] * X[b, 0])) if B else np.ones(self.E)

def shadow_share(S, nsrc=8, tmax=None, seed=0):
    """доля нормы, входящей в событие, которая уходит в тень (средняя по событиям с входом) — «незнание» на событие (Λ, §538)."""
    X = S.X; rng = np.random.default_rng(seed); L = np.abs(X[:, 0]).max(); tmax = 0.5 * L if tmax is None else tmax
    cand = np.nonzero((np.abs(X[:, 0] + 0.5 * L) < 1) & (np.linalg.norm(X[:, 1:], axis=1) < 2))[0]; out = []
    for s in rng.choice(cand, min(nsrc, len(cand)), replace=False):
        res, amp, _ = S.run({int(s): np.array([1.0 + 0j])})
        vin = np.array([(np.abs(amp[li][:, 0]) ** 2).sum() if len(li) else 0.0 for li, _, _ in S.legs])
        m = (vin > 1e-12) & (np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) < L - 2); out.append(float((res[m, 0] / vin[m]).mean()))
    return np.array(out)
