"""ВОЛНА НА САМОМ МИРЕ (журнал track31-doc §559, §565). Два шага, которые отделяли опыт `gwpair31` (ядро на конусе, гладкие линии) от мира:
(1) конечное Λ: ядро счёта ΛJ₁(Λτ)/τ = 4π(G₀ − G_Λ) (безмассовая минус массивная запаздывающие функции) — при Ω < Λ массивная часть не излучает, волна та же, что на конусе;
(2) дискретные события: источник в покое — цепочка мира31, сила e^{iΩs} по её часам, поле на событиях среза — счёт (τ̂ из числа событий в интервале), против континуума той же линии;
    волна переносится, если отношение «счёт / континуум» при Ω то же, что в статике, и сдвига фазы нет.
Запуск: python gwworld_31.py."""
import os, sys, math
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from scipy.special import j1
from scipy.integrate import quad

def finite_lambda(Oms=(0.1, 0.5, 0.9, 1.1, 2.0), R=60.0, Lm=1.0):
    """амплитуда × R волны от источника cos Ωt в покое с ядром ΛJ₁(Λτ)/τ (конус — 1)."""
    out = []
    for Om in Oms:
        def comp(f):
            g = lambda u: f(Om * math.sqrt(u * u + R * R)) * Lm * j1(Lm * u) / math.sqrt(u * u + R * R)
            return quad(g, 1e-9, 400, limit=4000)[0] + quad(g, 400, 4000, limit=8000)[0]
        out.append((Om / Lm, math.hypot(comp(math.cos), comp(math.sin)) * R))
    return out

def on_world(Oms=(0.0, 0.3, 0.6, 1.0), lamg=0.75, ring=(3.5, 6.0)):
    """[(Ω, |счёт/континуум|, фаза)] на кольце среза ring; источник — самая длинная цепочка в трубке у оси, часы — время её событий."""
    from goldlab.world import store
    from goldlab.world.slice import rel_rows, longest_chain
    W = store.load('мир31'); X = W['X']; A = W['A']; n = len(X); h = float(W['h']); d = int(W['d']); lam = lamg / float(W['g']); XA = X[A]; t = X[:, 0]
    m = np.nonzero((np.abs(X[:, 1]) < 0.6) & (np.abs(X[:, 2]) < 0.6) & (np.abs(X[:, 3]) < 0.6) & (np.abs(t) < h - 1))[0]; m = m[np.argsort(X[m, 0], kind='stable')]
    ch = m[longest_chain(X[m], rel_rows(X, m, m))]; fa = rel_rows(X, np.array([ch[0]]))[0]; pb = rel_rows(X, np.arange(n), np.array([ch[-1]]))[:, 0]; ni = int((fa & pb).sum())
    dtau = 2 * h * ((ni + 0.5) / n) ** (1 / d) / len(ch); S = X[ch]; st = S[:, 0] - S[0, 0]
    Nca = rel_rows(X, ch).astype(np.float32) @ rel_rows(X, np.arange(n), A).astype(np.float32); tauc = 2 * h * ((Nca + 0.5) / n) ** (1 / d); Kc = np.where(rel_rows(X, ch, A), lam * j1(lam * tauc) / tauc, 0.0)
    ts_ = np.linspace(S[0, 0], S[-1, 0], 6000); taus = ts_ - S[0, 0]; dts = np.gradient(taus)
    D = XA[None, :, :] - np.stack([ts_, 0 * ts_, 0 * ts_, 0 * ts_], 1)[:, None, :]; s2 = D[..., 0] ** 2 - (D[..., 1:] ** 2).sum(-1); tt = np.sqrt(np.maximum(s2, 1e-12))
    Kx = np.where((D[..., 0] > 0) & (s2 > 0), lam * j1(lam * tt) / tt, 0.0); rp = lambda s: np.where(s < 5, np.sin(0.5 * math.pi * s / 5) ** 2, 1.0)
    r = np.sqrt((XA[:, 1:] ** 2).sum(1)); ok = (r > ring[0]) & (r < ring[1]) & (np.abs(XA[:, 0]) < 2); out = []
    for Om in Oms:
        Uc = ((dtau * rp(st) * np.exp(1j * Om * st))[:, None] * Kc).sum(0); Ux = ((dts * rp(taus) * np.exp(1j * Om * taus))[:, None] * Kx).sum(0)
        q = (Uc[ok] * np.conj(Ux[ok])).sum() / (np.abs(Ux[ok]) ** 2).sum(); out.append((Om, abs(q), float(np.angle(q))))
    return out, lam

if __name__ == '__main__':
    for a, b in finite_lambda(): print('конечное Λ: Ω/Λ = %.1f — амплитуда × R = %.4f' % (a, b))
    o, lam = on_world()
    for Om, a, ph in o: print('мир31 (Λ = %.2f): Ω = %.1f — счёт / континуум %.3f, фаза %+.3f' % (lam, Om, a, ph))
