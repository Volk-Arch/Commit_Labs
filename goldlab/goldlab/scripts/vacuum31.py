"""Вакуум 3+1 из порядка (журнал track31-doc §502, §504): Соркин — Джонстон на нашем пропагаторе. K — «J0(mτ̂) на сравнимую пару» (запаздывающий (□ + m²)^{−2}),
τ̂ — счётом событий в интервале; W₊ — положительная часть i(K − Kᵀ). Ожидание вне конуса: W = K0(mσ)/π (σ — расстояние, по нему только читаем; порядок его не знает).
Вопрос §502: превышение в 1.5–2 раза на больших σ — это конечный ромб? Ответ даёт ход отношения W/(K0/π) с размером ромба: если ромб растёт, а отношение на тех же σ
идёт к 1 — да. Мир — кристалл-ромб и (POIS=1 или WORLDS=both) пуассоновский посев той же плотности.
Запуск (расчётная сессия):  HH=5.5,7,8.5 MS=0.6,1.0 WORLDS=both GPU=1 python vacuum31.py
  HH — полувысоты ромба через запятую (n ≈ 4000·(h/5.5)⁴ при ρ = 2: 7 → ~10 500, 8.5 → ~23 000); MS — массы; RHO = 2; SMOOTH=1 — сглаженное правило (окно cos² к краю);
  GPU=1 — cupy (float64). Память ≈ 4·n²·8 байт (n = 23 000 → ~17 ГБ); время — одно разложение n × n на массу.
  Итог — таблица по корзинам σ и файл work/vacuum31_<мир>_h<h>_m<m>.npz (σ, Re W, число пар в корзине)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from scipy.special import k0
from goldlab.world import regions as Wd
from goldlab.world.order import causal
from goldlab.world.propagator import mm_dim, sj_wightman, interval_tau
RHO = float(os.environ.get('RHO', '2')); HS = [float(v) for v in os.environ.get('HH', '5.5').split(',')]; MS = [float(v) for v in os.environ.get('MS', '1.0').split(',')]
WORLDS = {'crystal': ['кристалл'], 'pois': ['посев'], 'both': ['кристалл', 'посев']}[os.environ.get('WORLDS', 'pois' if os.environ.get('POIS') else 'crystal')]
GPU = bool(os.environ.get('GPU')); SMOOTH = bool(os.environ.get('SMOOTH')); CEN = float(os.environ.get('CEN', '0.45'))
WORK = os.environ.get('GOLDLAB_WORK', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work')); os.makedirs(WORK, exist_ok=True)

def world(kind, h, seed=1):
    if kind == 'посев':
        rs = np.random.default_rng(seed); Y = rs.uniform(-h, h, (rs.poisson(RHO * (2 * h) ** 4), 4)); return Y[np.abs(Y[:, 0]) + np.linalg.norm(Y[:, 1:], axis=1) <= h]
    return Wd.gold31(RHO, 'diamond', H=2 * h).X

for kind in WORLDS:
    for h in HS:
        T0 = time.time(); X = world(kind, h); X = X[np.argsort(X[:, 0], kind='stable')]; n = len(X)
        print('%s, ρ = %g, полувысота %g: событий %d, память ≈ %.1f ГБ' % (kind, RHO, h, n, 4 * n * n * 8 / 1e9), flush=True)
        C = causal(X); d, _ = mm_dim(C); tau = interval_tau(C, n, h, 4)          # d = 4 точно; d̂ — проверка (§523)
        r = np.linalg.norm(X[:, 1:], axis=1); cen = np.nonzero(np.abs(X[:, 0]) + r < CEN * h)[0]
        dx = X[cen][:, None, :] - X[cen][None, :, :]; s2 = (dx[..., 1:] ** 2).sum(-1) - dx[..., 0] ** 2; iu = np.triu_indices(len(cen), 1); s2 = s2[iu]; sp = s2 > 0.05; sig = np.sqrt(s2[sp])
        print('   d̂ = %.3f, центр %d событий, пар вне конуса %d, интервалы %.0f с' % (d, len(cen), sp.sum(), time.time() - T0), flush=True)
        if SMOOTH:
            q = (np.abs(X[:, 0]) + r) / h; f = np.where(q < 0.5, 1.0, np.where(q < 1, np.cos(np.pi / 2 * (q - 0.5) / 0.5) ** 2, 0.0))   # окно: 1 в центре, cos² к краю
        for m in MS:
            T1 = time.time()
            if SMOOTH:
                from scipy.special import j0
                A = np.where(C, j0(m * tau.astype(np.float64)), 0.0); A = f[:, None] * (A - A.T) * f[None, :]; S = A.T @ A; w, V = np.linalg.eigh(S); w = np.sqrt(np.maximum(w, 0)); Vr = V[cen]; W = 0.5 * (Vr * w) @ Vr.T; del A, S, V
            else:
                W = sj_wightman(C, n, h, d, m, rows=cen, tau=tau, gpu=GPU).real
            wr = W[iu][sp]; edges = np.arange(0.2, 2 * CEN * h, 0.3); idx = np.digitize(sig, edges); rows = []
            print('   m = %g (разложение %.0f с):    σ     Re W     K0(mσ)/π   отношение   пар' % (m, time.time() - T1), flush=True)
            for b in range(1, len(edges)):
                s = idx == b
                if s.sum() > 20:
                    sm = sig[s].mean(); ex = k0(m * sm) / math.pi; rows.append((sm, wr[s].mean(), ex, s.sum())); print('      %6.2f  %9.5f  %9.5f   %7.3f   %6d' % (sm, wr[s].mean(), ex, wr[s].mean() / ex, s.sum()), flush=True)
            np.savez(os.path.join(WORK, 'vacuum31_%s_h%g_m%g%s.npz' % ('crys' if kind == 'кристалл' else 'pois', h, m, '_smooth' if SMOOTH else '')), rows=np.array(rows), n=n, d=d)
        del C, tau
