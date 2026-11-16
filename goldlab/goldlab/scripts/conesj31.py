"""ЦЕНА ОДНОЙ МОДЫ НА НАШЕМ МИРЕ — вакуум нашего пропагатора на конусе (журнал track31-doc §541). Ни оператора среза, ни слоя, ни решётки.
Мир: конус из k четвертей кристалла (instruments/cone.py; k = 4 — плоский, 3 — дефицит π/2, 5 — избыток), порядок — путь по конусу.
Пропагатор — счёт J0(mτ̂) на сравнимой паре (world.propagator; = 8π·(□ + m²)⁻² запаздывающий), τ̂ — из числа событий в интервале: τ̂ = (24(N + ½)/(πρ))^{1/4}.
Вакуум — положительная часть i(K − Kᵀ) (Соркин — Джонстон, `sj_wightman`); ⟨φφ⟩ в событии — диагональ W.
Цена: эффективное действие Γ, ∂Γ/∂m² = −½∫⟨φ²⟩; у конуса Γ = −(1/16πG)·2δ·A (A — площадь оси в ромбе, 2h²). Для счётного ядра W_c = −8π·∂W/∂m², поэтому
D_c(m) = ½[(Σ₃ − ¾Σ₄) − (Σ₅ − 5⁄4·Σ₄)]/ρ (Σ_k — сумма диагонали W_c по событиям мира k) даёт d²(1/G)/d(m²)² = D_c/(πA). Континуум: D_c = A/(12m²).
ИТОГ (§541) ✗: вакуум SJ конечного ромба для цены моды не годится. ⟨φ²⟩ на событие растёт с размером мира (плоский, m = 1: 1.94 → 2.71 при h = 6 → 7),
линейная по дефициту часть у оси (события четвертей сопоставлены одно к одному) −0.19 → −0.28 — растёт с миром и противоположна континууму по знаку; суммы по миру
на порядок больше A/(12m²). Нужен вакуум глубоко внутри большого мира (n ≫ 10⁴ — SJ плотный n²) или местный вакуум.
Запуск: python conesj31.py (HH = 6, MS = 0.5,1,2; KS = 4,3,5)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from scipy.special import j0
from goldlab.instruments import cone as C
h = float(os.environ.get('HH', '6')); rho = 1.0; MS = [float(v) for v in os.environ.get('MS', '0.5,1,2').split(',')]; KS = [int(v) for v in os.environ.get('KS', '4,3,5').split(',')]
EDGE = float(os.environ.get('EDGE', '0'))                       # не считать события ближе EDGE к краю ромба (0 — все)
T0 = time.time(); S = {}
for k in KS:
    W = C.cone_world(k, rho, h); X = np.asarray(W); n = len(X)
    Cm = np.unpackbits(W.bits, axis=1, bitorder='little')[:, :n].astype(bool).T            # Cm[i, j] = i ≺ j (bits[j] — прошлое j)
    Cf = Cm.astype(np.float32); N = Cf @ Cf; del Cf
    tau = np.where(Cm, (24 * (N + 0.5) / (math.pi * rho)) ** 0.25, 0.0); del N
    rr = np.hypot(np.hypot(X[:, 1], X[:, 2]), X[:, 3]); inner = (np.abs(X[:, 0]) + rr) < h - EDGE
    S[k] = []
    for m in MS:
        A = np.where(Cm, j0(m * tau), 0.0); A = A - A.T; w, V = np.linalg.eigh(A.T @ A); w = np.sqrt(np.maximum(w, 0))
        d = 0.5 * (V ** 2 * w[None, :]).sum(1)                                                 # Re W_c(x, x)
        S[k].append(d[inner].sum()); del A, V
        print('k = %d (событий %d): m = %.2f, Σ W_c = %.4f   %.0f с' % (k, n, m, S[k][-1], time.time() - T0), flush=True)
if all(k in S for k in (3, 4, 5)):
    Aax = 2 * (h - EDGE) ** 2
    for i, m in enumerate(MS):
        d3 = S[3][i] - 0.75 * S[4][i]; d5 = S[5][i] - 1.25 * S[4][i]; Dc = 0.5 * (d3 - d5) / rho
        print('m = %.2f: Δ₃ = %+.4f, Δ₅ = %+.4f; D_c = %+.4f, континуум A/(12m²) = %.4f; d²(1/G)/d(m²)² = %+.5f (континуум %.5f)'
              % (m, d3, d5, Dc, Aax / (12 * m * m), Dc / (math.pi * Aax), 1 / (12 * math.pi * m * m)), flush=True)
