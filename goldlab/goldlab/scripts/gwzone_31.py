"""ВОЛНА ТЯГОТЕНИЯ В ВОЛНОВОЙ ЗОНЕ НА САМОМ МИРЕ (журнал §565; задание расчётной сессии C). Плоский мир 3+1 — кристалл плотности 1 в ромбе полувысоты H (порядок — конус Минковского).
Источник в покое — тело: все события шара |x| < B (SRC=ball:B, вес события 1/(ρ·объём шара)) или одна цепочка у оси (SRC=chain); сила e^{iΩs} по времени событий, включение — плавное за 5.
Одна цепочка на больших r недобирает ядро у конуса (событий источника меньше, чем нужно на ширину ядра) — физичный источник — тело (§565).
Наблюдатели — NOBS событий слоя |t − t₀| < 0.5 на кольцах R1 < r < R2, t₀ = H − R2 − 1 (позже всего: позади вся история источника — включение и хвост ядра). Поле в наблюдателе — счёт (law.count_field31): U(a) = −Σ_{s ≺ a} dτ·w(s)·ΛJ₁(Λτ̂)/τ̂, τ̂ — из ЧИСЛА событий в интервале (s, a):
τ̂ = (24(N + ½)/(πρ))^{1/4}. Эталон — та же линия в континууме (точный τ). Волна переносится на мир, если (счёт / континуум) при Ω равно статическому (Ω = 0), фаза не сдвинута,
и амплитуда·r не зависит от r в волновой зоне (r ≫ 2π/Ω).
Счёт числа событий в интервале — через слой: для наблюдателя a с направлением n̂ события интервала (s, a) лежат в полосе t − n̂·x ∈ (w_s, w_a) — сортировка по w, затем точная проверка.
Переменные: H (45), RINGS ('12,16;24,28;36,40'), NOBS (60 на кольцо), OMS ('0,0.3,0.6'), LAMG (0.75 — Λ = LAMG при плотности 1), PROC (ядер), OUT (work/gwzone31.npz).
Запуск: H=45 RINGS='12,16;24,28;36,40' NOBS=60 PROC=16 python goldlab/scripts/gwzone_31.py   (проба: H=16 RINGS='6,8;10,12' NOBS=20)."""
import os, sys, math, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from scipy.special import j1
from goldlab.world.core import crystal, r_for_density

H = float(os.environ.get('H', '45')); NOBS = int(os.environ.get('NOBS', '60')); LAM = float(os.environ.get('LAMG', '0.75')); PROC = int(os.environ.get('PROC', '1'))
SRC = os.environ.get('SRC', 'ball:1.5')                                  # chain — одна цепочка у оси; ball:B — все события тела |x| < B (§565)
RINGS = [tuple(float(v) for v in p.split(',')) for p in os.environ.get('RINGS', '12,16;24,28;36,40').split(';')]
OMS = [float(v) for v in os.environ.get('OMS', '0,0.3,0.6').split(',')]
OUT = os.environ.get('OUT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'work', 'gwzone31.npz'))
rp = lambda s: np.where(s < 5, np.sin(0.5 * math.pi * np.clip(s, 0, 5) / 5) ** 2, 1.0)
K = lambda tau: LAM * j1(LAM * tau) / tau

def build():
    T0 = time.time(); X = crystal([(-H, H)] * 4, r_for_density(1.0, 4)); X = X[np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) < H]
    rho = len(X) / (math.pi * (2 * H) ** 4 / 24); print('мир: %d событий, ρ = %.4f, %.0f с' % (len(X), rho, time.time() - T0), flush=True); return X, rho

def source(X):
    if SRC.startswith('ball'):
        B = float(SRC.split(':')[1]); m = np.nonzero((np.linalg.norm(X[:, 1:], axis=1) < B) & (np.abs(X[:, 0]) < H - 1 - B))[0]; return m[np.argsort(X[m, 0])], 1.0 / (RHO * 4 / 3 * math.pi * B ** 3)
    m = np.nonzero((np.abs(X[:, 1:]) < 0.6).all(1) & (np.abs(X[:, 0]) < H - 1))[0]; m = m[np.argsort(X[m, 0])]; Y = X[m]; n = len(m); L = np.ones(n, int); P = -np.ones(n, int)
    for j in range(n):
        d = Y[j] - Y[:j]; pa = np.nonzero(d[:, 0] > np.sqrt((d[:, 1:] ** 2).sum(1)))[0]
        if len(pa): k = pa[np.argmax(L[pa])]; L[j] = L[k] + 1; P[j] = k
    j = int(np.argmax(L)); ch = []
    while j >= 0: ch.append(m[j]); j = P[j]
    ch = np.array(ch[::-1]); S = X[ch]; return ch, (S[-1, 0] - S[0, 0]) / max(len(ch) - 1, 1)

def observers(X, rng):
    r = np.linalg.norm(X[:, 1:], axis=1); out = []
    for lo, hi in RINGS:
        t0 = H - hi - 1.0                                                     # наблюдатели как можно позже: у них за спиной вся история источника (включение и хвост ядра)
        c = np.nonzero((np.abs(X[:, 0] - t0) < 0.5) & (r > lo) & (r < hi))[0]; out.append(rng.choice(c, min(NOBS, len(c)), replace=False))
    return out

def one(args):
    """счёт и континуум в наблюдателе a: (U_count[Ω], U_cont[Ω])."""
    a, = args; Xa = X[a]; nh = Xa[1:] / np.linalg.norm(Xa[1:]); w = X[:, 0] - X[:, 1:] @ nh; o = np.argsort(w, kind='stable'); ws = w[o]
    S = X[CH]; st = S[:, 0] - T0S; dS = Xa - S; s2 = dS[:, 0] ** 2 - (dS[:, 1:] ** 2).sum(1); ok = (dS[:, 0] > 0) & (s2 > 0); tauh = np.zeros(len(CH))
    for k in np.nonzero(ok)[0]:
        lo, hi = np.searchsorted(ws, [w[CH[k]] + 1e-12, w[a] - 1e-12]); E = X[o[lo:hi]]
        if len(E):
            d1 = E - S[k]; d2 = Xa - E; inn = (d1[:, 0] > 0) & (d1[:, 0] ** 2 > (d1[:, 1:] ** 2).sum(1)) & (d2[:, 0] > 0) & (d2[:, 0] ** 2 > (d2[:, 1:] ** 2).sum(1)); N = int(inn.sum())
        else: N = 0
        tauh[k] = (24 * (N + 0.5) / (math.pi * RHO)) ** 0.25
    Kc = np.where(ok, K(np.maximum(tauh, 1e-9)), 0.0)
    ts = np.linspace(T0S, S[:, 0].max(), 20000); tt = ts - T0S; dts = np.gradient(tt); D0 = Xa[0] - ts; s2x = D0 ** 2 - (Xa[1:] ** 2).sum(); okx = (D0 > 0) & (s2x > 0)
    Kx = np.where(okx, K(np.sqrt(np.maximum(s2x, 1e-12))), 0.0)
    Uc = np.array([-(DTAU * rp(st) * np.exp(1j * Om * st) * Kc).sum() for Om in OMS]); Ux = np.array([-(dts * rp(tt) * np.exp(1j * Om * tt) * Kx).sum() for Om in OMS])
    return Uc, Ux

def init(X_, CH_, RHO_, DTAU_, T0S_):
    global X, CH, RHO, DTAU, T0S; X, CH, RHO, DTAU, T0S = X_, CH_, RHO_, DTAU_, T0S_

if __name__ == '__main__':
    X, RHO = build(); CH, DTAU = source(X); S = X[CH]; T0S = S[:, 0].min()
    print('источник (%s): %d событий, t от %.1f до %.1f, вес события %.4f; Λ = %.2f, Ω = %s' % (SRC, len(CH), S[0, 0], S[-1, 0], DTAU, LAM, OMS), flush=True)
    obs = observers(X, np.random.default_rng(0)); res = []
    for (lo, hi), A in zip(RINGS, obs):
        T0 = time.time()
        if PROC > 1:
            import multiprocessing as mp
            with mp.Pool(PROC, initializer=init, initargs=(X, CH, RHO, DTAU, T0S)) as pool: R = pool.map(one, [(a,) for a in A])
        else: R = [one((a,)) for a in A]
        Uc = np.array([x[0] for x in R]); Ux = np.array([x[1] for x in R]); r = np.linalg.norm(X[A, 1:], axis=1)
        Q = lambda m: (Uc[m] * np.conj(Ux[m])).sum(0) / (np.abs(Ux[m]) ** 2).sum(0); allm = np.ones(len(A), bool); q = Q(allm)
        jk = np.array([(lambda m: (m.__setitem__(i, False), Q(m))[1])(allm.copy()) for i in range(len(A))]); rel = np.abs(jk) / np.abs(jk[:, :1])
        err = np.sqrt((len(A) - 1) * np.var(rel, axis=0)); eph = np.sqrt((len(A) - 1) * np.var(np.angle(jk), axis=0)); res.append(dict(ring=(lo, hi), r=r, Uc=Uc, Ux=Ux, q=q))
        line = '; '.join('Ω = %g: счёт/континуум %.4f, к статике %.4f ± %.4f, фаза %+.4f ± %.4f, |U|·r континуум %.4f' % (Om, abs(q[i]), abs(q[i]) / abs(q[0]), err[i], np.angle(q[i]), eph[i], np.mean(np.abs(Ux[:, i]) * r))
                         for i, Om in enumerate(OMS))
        print('кольцо %g–%g (%d наблюдателей, %.0f с): %s' % (lo, hi, len(A), time.time() - T0, line), flush=True)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, H=H, LAM=LAM, OMS=OMS, rings=np.array(RINGS), **{'Uc%d' % i: x['Uc'] for i, x in enumerate(res)}, **{'Ux%d' % i: x['Ux'] for i, x in enumerate(res)}, **{'r%d' % i: x['r'] for i, x in enumerate(res)})
    print('файл:', OUT)
