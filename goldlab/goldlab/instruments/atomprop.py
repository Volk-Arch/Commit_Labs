"""АТОМ / СВЯЗАННЫЕ СОСТОЯНИЯ НА ПРОПАГАТОРЕ ЧИСТОГО ПОРЯДКА — ЕДИНЫЙ ПРИБОР (G1, §682–684).
Одно место для всех опытов (не разбросано по скриптам): пропагатор с безмассовой конусной частью на СВЯЗЯХ,
не-квенченная обратная связь с ВЕКТОРной связью B=−2mU/ρ, чтение уровня гармонической инверсией по каналам радиус×время.
Механизм проверен §45 (`two_body_wc`, Вик–Каткоски, обмен светом по связям, вещественно без i; B_пары/B_μ=0.980).
Без среза, без нитей, без символа k(λ), без полосы Kres. Интервал τ̂ — из счёта событий между (канон stream.tau_hat).
  G[x,y] = −m·J1(mτ)/(4πτ) на сравнимых парах (хвост/(8π))  +  c на связях, c=√ρ/(2π√6)  (ориентация: y ≺ x);
  φ[x] = Σ_{y≺x} G[x,y]·src[y];  src[x] = f[x] + B[x]·φ[x];  B = −2m·U/ρ — (ω−U)²≈ω²−2ωU при ω≈m (сдвиг U, не U/2m);
  уровень = самая долгоживущая мода (min |γ|) в окне; энергия связи B = ω_free − ω_coupled (разность, не ω−m).
Поле U — из порядка: instruments.field.field_links (счёт связей, 1/r §24) + nucleus (трубка). См. scripts/atom_prop31.py."""
import math
import numpy as np
from scipy.special import j1
from goldlab.world.stream import tau_hat
from goldlab.instruments import hinv as Hv


def intervals(X, C, rho, mode='count', N=None):
    """интервалы пар: 'count' — τ̂ из счёта (чистый порядок, без координат); 'exact' — √(dt²−dx²) (координатное чтение, сверка).
    Возвращает (tau_all float32 в ориентации C[i,j]=i≺j, N или None)."""
    if N is None:
        Cf = C.astype(np.float32); N = Cf @ Cf; del Cf
    if mode == 'exact':
        d = X[:, None, :] - X[None, :, :]
        tau = np.sqrt(np.maximum(d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1), 0)).astype(np.float32); del d
    else:
        tau = np.where(C, tau_hat(N, rho, 4, 0.5).astype(np.float32), np.float32(0))
    return tau, N


def prop_matrix(X, C, m, rho, mode='count', N=None):
    """пропагатор §45 в ориентации G[x,y] при y≺x (строка x = предшественники): хвост/(8π) на парах + c на СВЯЗЯХ.
    Возвращает G (float32, contiguous). N можно передать готовый (экономия n³)."""
    tau, N = intervals(X, C, rho, mode, N)
    Lk = C & (N == 0)
    tt = np.maximum(tau, 1e-12); c = math.sqrt(rho) / (2 * math.pi * math.sqrt(6))
    G = np.where(C, (-m * j1(m * tt) / (4 * math.pi * tt)).astype(np.float32), np.float32(0))
    G[Lk] += c
    G = np.ascontiguousarray(G.T)
    del tau, tt, Lk
    return G


def respond(G, f, B):
    """не-квенченная обратная связь (Дайсон на порядке): φ[x]=G[x,:x]·src[:x], src[x]=f[x]+B[x]·φ[x]. B=0 — свободный отклик."""
    n = len(f); phi = np.zeros(n, complex); src = f.astype(complex).copy()
    for x in range(n):
        phi[x] = G[x, :x] @ src[:x]
        src[x] = f[x] + B[x] * phi[x]
    return phi


def channels(phi, r, t, Rmax=5.0, nsh=5, dtb=0.5):
    """каналы радиус×время (§45 chan): биннинг от t=0 по всему времени, нормировка на счёт × объём.shell."""
    sh = np.linspace(0, Rmax, nsh + 1); rd = r < Rmax
    tr = t[rd]; rr = r[rd]; nb = int(t.max() / dtb) + 1
    kb = np.minimum((tr / dtb).astype(int), nb - 1); b = np.digitize(rr, sh) - 1
    ok = (b >= 0) & (b < nsh)
    Y = np.zeros((nsh, nb), complex); Cn = np.zeros((nsh, nb))
    np.add.at(Y, (b[ok], kb[ok]), phi[rd][ok]); np.add.at(Cn, (b[ok], kb[ok]), 1)
    Y = Y / np.maximum(Cn, 1) * (4 / 3 * np.pi * (sh[1:] ** 3 - sh[:-1] ** 3))[:, None]
    return Y[np.linalg.norm(Y, axis=1) > 0], dtb


def pick_mode(Y, dtb, lo, hi, K=10, skip=1.5):
    """уровень — САМАЯ ДОЛГОЖИВУЩАЯ мода (min |γ|) в окне [|ω|∈(lo,hi), |γ|<0.3]; пропуск skip/dtb отсчётов (переходный процесс).
    Возвращает (ω, γ) или (nan, nan). Пучок пробует K=10,8,6,4 (пустые каналы дают нулевые синг. числа)."""
    k0 = int(skip / dtb); om = ga = np.array([])
    for KK in (K, 8, 6, 4):
        try:
            om, ga, w = Hv.pencil(Y[:, k0:-1], dtb, KK); break
        except (np.linalg.LinAlgError, ValueError):
            continue
    if not len(om): return float('nan'), float('nan')
    ok = (np.abs(om) > lo) & (np.abs(om) < hi) & (np.abs(ga) < 0.3)
    if not ok.any(): return float('nan'), float('nan')
    idx = np.nonzero(ok)[0]; j = idx[np.argmin(np.abs(ga[idx]))]
    return abs(om[j]), abs(ga[j])


def binding(X, C, m, rho, U, alpha, mode='count', Rmax=5.0, nsh=5, dtb=0.5, N=None, r_n=1.0):
    """энергия связи атома на пропагаторе: B = ω_free − ω_coupled (§45). U — поле из порядка на событиях.
    Возвращает dict: B, w_free, w_coup, g_coup, A_eff (−⟨U·r⟩ по r∈[2,3]), G (для повторного использования)."""
    G = prop_matrix(X, C, m, rho, mode, N)
    t = X[:, 0] - X[:, 0].min(); r = np.linalg.norm(X[:, 1:], axis=1)
    f = np.zeros(len(X), complex); s = t < 0.45; f[s] = np.exp(-alpha * m * r[s])   # источник §45: все события t<0.45
    Y0, _ = channels(respond(G, f, np.zeros(len(X))), r, t, Rmax, nsh, dtb)
    w_free, g_free = pick_mode(Y0, dtb, 0.7 * m, 2.0 * m)
    B = -2 * m * U / rho
    Y1, _ = channels(respond(G, f, B), r, t, Rmax, nsh, dtb)
    w_coup, g_coup = pick_mode(Y1, dtb, 0.6 * w_free, 0.999 * w_free)
    ss = (r > 2) & (r < 3) & (t > 4)
    A_eff = float(-np.mean((U * r)[ss])) if ss.any() else float('nan')
    return {'B': w_free - w_coup, 'w_free': w_free, 'w_coup': w_coup, 'g_free': g_free, 'g_coup': g_coup, 'A_eff': A_eff, 'G': G}
