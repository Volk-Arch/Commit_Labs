#!/usr/bin/env python3
"""ШАХМАТНАЯ ДОСКА ФЕЙНМАНА НА ПОЛЯРНОМ СОБЫТИИ: масса — одно число.

Нога несёт два компонента: R и L (киральность). Блоки ядра события (2·выходы × 2·входа):
  R → R: exp(−κ/m₀) при η_out > η_in   (R всегда поворачивает «вправо» — без массы уходит к скорости света вправо)
  L → L: exp(−κ/m₀) при η_out < η_in
  R ↔ L: i·ε·exp(−κ/m₀) — смена киральности с фазой i (как в доске Фейнмана: масса = амплитуда переворота).
κ — излом пути. Событие = ближайшая изометрия, лишнее — в тень. Буст сохраняет знак Δη ⇒ ковариантно; зеркало P: R ↔ L.
Гипотеза: ε — масса сразу в двух ролях: (1) «тяжесть» — стоящий квант расплывается тем медленнее, чем больше ε;
(2) часы — частота колебаний фазы по собственному времени растёт с ε. Тогда масса — одно число.
Меряем: расплывание |x|/t стоящего кванта (нога быстроты 0 на оси, начальный спинор (R + L)/√2), частоту фазы по τ
(и её согласие), долю в мире; для контроля — правило без ограничения на поворот (R и L одинаковы)."""
import sys, math, numpy as np
_a = sys.argv; sys.argv = sys.argv[:1]
import chiral as CH
from momentum import mink, poisson_world
sys.argv = _a

class Checker:
    def __init__(self, X, m0, eps, turn=True, tol=1e-13, kind='доска'):
        n = len(X); self.X = X; self.n = n
        d = X[None, :, :] - X[:, None, :]; R = d[..., 0] > np.abs(d[..., 1]) + 1e-12
        Rf = R.astype(np.float32); L = R & ~((Rf @ Rf) > 0)
        I, J = np.nonzero(L); self.I, self.J = I, J; self.E = len(I); self.dv = X[J] - X[I]
        self.rap = np.arctanh(self.dv[:, 1] / self.dv[:, 0])
        ein = [[] for _ in range(n)]; eout = [[] for _ in range(n)]
        for e in range(self.E): eout[I[e]].append(e); ein[J[e]].append(e)
        self.eout = eout; self.order = np.argsort(X[:, 0], kind='stable'); self.legs = []
        tau = lambda v: np.sqrt(np.maximum(mink(v, v), 0))
        for k in range(n):
            li, lo = np.array(ein[k], int), np.array(eout[k], int)
            if len(li) and len(lo):
                so = self.dv[lo][:, None, :] + self.dv[li][None, :, :]
                kap = tau(so) - tau(self.dv[lo])[:, None] - tau(self.dv[li])[None, :]; base = np.exp(-kap / m0)
                de = self.rap[lo][:, None] - self.rap[li][None, :]
                if kind == 'дирак':       # клиффордово произведение в 1+1: d̸_out d̸_in = diag(v_out u_in, u_out v_in) — каждая часть буст-инвариантна
                    uo, vo = self.dv[lo, 0] + self.dv[lo, 1], self.dv[lo, 0] - self.dv[lo, 1]
                    ui, vi = self.dv[li, 0] + self.dv[li, 1], self.dv[li, 0] - self.dv[li, 1]
                    RR = np.exp(-np.outer(vo, ui) / m0); LL = np.exp(-np.outer(uo, vi) / m0)
                    MIX = 1j * eps * np.exp(-mink(self.dv[lo][:, None, :], self.dv[li][None, :, :]) / m0)
                    K = np.block([[RR, MIX], [MIX, LL]])
                else:
                    if turn: RR, LL = base * (de > 1e-9), base * (de < -1e-9)
                    else: RR = LL = base
                    K = np.block([[RR, 1j * eps * base], [1j * eps * base, LL]])
                U, s, Vt = np.linalg.svd(K, full_matrices=False); keep = s > tol * s.max(); V = U[:, keep] @ Vt[keep]
            else: V = np.zeros((2 * len(lo), 2 * len(li)), complex)
            self.legs.append((li, lo, V))

    def run(self, src, e0, spin):
        amp = np.zeros((self.E, 2), complex); res = 0.0
        for k in self.order:
            li, lo, V = self.legs[k]
            vin = np.concatenate([amp[li, 0], amp[li, 1]])
            vout = V @ vin if len(li) and len(lo) else np.zeros(2 * len(lo), complex)
            res += (np.abs(vin) ** 2).sum() - (np.abs(vout) ** 2).sum()
            m = len(lo); amp[lo, 0] = vout[:m]; amp[lo, 1] = vout[m:]
            if k == src: amp[e0] += spin
        return amp, res

def analyse(W, src, e0, spin):
    amp, res = W.run(src, e0, spin); X = W.X; t0, x0 = X[src]
    sp, inw = [], []
    for dt in (2.0, 4.0, 8.0, 12.0):
        t = t0 + dt; cr = (X[W.I, 0] < t) & (X[W.J, 0] >= t)
        xm = X[W.I, 1] + (X[W.J, 1] - X[W.I, 1]) * (t - X[W.I, 0]) / (X[W.J, 0] - X[W.I, 0])
        p = (np.abs(amp[cr]) ** 2).sum(1); P = p.sum(); sp.append(math.sqrt((xm[cr] ** 2 * p).sum() / P) / dt if P else np.nan); inw.append(P)
    # часы: проекция на начальный спинор, фаза против τ (ноги внутри конуса, τ > 1)
    b = W.J; dt_ = X[b, 0] - t0; dx = X[b, 1] - x0; tau = np.sqrt(np.maximum(dt_ ** 2 - dx ** 2, 0))
    A = amp @ spin.conj(); ok = (tau > 1.0) & (np.abs(A) > 0); w = np.abs(A[ok]) ** 2; ph = np.angle(A[ok]); tt = tau[ok]
    ms = np.linspace(0, 4, 801); z = np.array([np.abs((w * np.exp(1j * (ph + m * tt))).sum()) / w.sum() for m in ms])
    z2 = np.array([np.abs((w * np.exp(1j * (ph - m * tt))).sum()) / w.sum() for m in ms])
    if z2.max() > z.max(): z = z2
    return sp, inw, ms[np.argmax(z)], z.max(), z[0]

if __name__ == '__main__':
    m0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.3
    w = CH.sym_world(4.0, 24.0); X = w.X
    for turn in (True, False):
        for eps in (0.0, 0.1, 0.3, 1.0, 3.0):
            W = Checker(X, m0, eps, turn)
            src = [k for k in range(W.n) if abs(X[k, 1]) < 1e-9 and -16 < X[k, 0] < -14][0]
            e0 = [e for e in W.eout[src] if abs(W.rap[e]) < 1e-9][0]
            spin = np.array([1, 1], complex) / math.sqrt(2)
            sp, inw, mf, zc, z0 = analyse(W, src, e0, spin)
            print(f'{"поворот R/L" if turn else "контроль R=L"}, ε = {eps}: расплывание |x|/t при Δt 2/4/8/12: {" ".join(f"{v:.3f}" for v in sp)}; '
                  f'в мире {inw[-1]:.2f}; часы: частота по τ {mf:.3f} (согласие {zc:.2f}, без частоты {z0:.2f})')
            sys.stdout.flush()

def packet(W, t0=-12.0, half=4.0, spin=None):
    """широкий пакет «покоя» (k ≈ 0): все ноги быстроты 0 из событий среза |t − t0| < 0.45, |x| < half — одинаковая амплитуда"""
    X = W.X; ev = [k for k in range(W.n) if abs(X[k, 0] - t0) < 0.45 and abs(X[k, 1]) < half]
    legs = [(k, e) for k in ev for e in W.eout[k] if abs(W.rap[e]) < 1e-9]
    amp = np.zeros((W.E, 2), complex); res = 0.0; inj = {}
    for k, e in legs: inj.setdefault(k, []).append(e)
    nrm = 1 / math.sqrt(len(legs))
    for k in W.order:
        li, lo, V = W.legs[k]
        vin = np.concatenate([amp[li, 0], amp[li, 1]])
        vout = V @ vin if len(li) and len(lo) else np.zeros(2 * len(lo), complex)
        res += (np.abs(vin) ** 2).sum() - (np.abs(vout) ** 2).sum(); m = len(lo); amp[lo, 0] = vout[:m]; amp[lo, 1] = vout[m:]
        for e in inj.get(k, []): amp[e] += spin * nrm
    out = []
    for dt in np.arange(1.0, 15.0, 1.0):
        t = t0 + dt; cr = (X[W.I, 0] < t) & (X[W.J, 0] >= t)
        xm = X[W.I, 1] + (X[W.J, 1] - X[W.I, 1]) * (t - X[W.I, 0]) / (X[W.J, 0] - X[W.I, 0])
        p = (np.abs(amp[cr]) ** 2).sum(1); P = p.sum(); c = np.abs(xm[cr]) < half - 1
        A = (amp[cr][c] @ spin.conj()).sum()
        out.append((dt, P, p[c].sum() / max(P, 1e-300), A))
    return out

def packet_report(W, label, spin):
    o = packet(W, spin=spin); A = np.array([r[3] for r in o]); ts = np.array([r[0] for r in o])
    ph = np.unwrap(np.angle(A)); slope = np.polyfit(ts[2:], ph[2:], 1)[0]
    print(f'   {label}: в центре (доля) по Δt 2/6/10/14: {" ".join(f"{o[i][2]:.2f}" for i in (1, 5, 9, 13))}; в мире {o[-1][1]:.2f}; '
          f'частота фазы центра {abs(slope):.3f}; |A| {" ".join(f"{abs(a):.2f}" for a in A[::3])}')

if __name__ == '__main__' and len(sys.argv) > 2 and sys.argv[2] == 'пакет':
    pass
