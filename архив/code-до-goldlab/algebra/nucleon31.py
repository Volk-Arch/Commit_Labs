"""Трек 3+1, блок 6: нуклон из лёгких кварков на решётке счёта (журнал `track31-doc` §17).
Вакуум — уравнение щели `gap31` (κ = 0 или малая масса: масса — от взаимодействия): дисперсия одетого кварка E(p) (расходящаяся часть c·Π вычтена — в бесцветном
она сокращается точно) и киральный угол φ(p) → спиноры Боголюбова u(p) = (A, B σ·p̂), A = √((1 + sin φ)/2), B = √((1 − sin φ)/2).
Три кварка с ε (закон Δ: пара — половина пары кварк — антикварк) на 6D узлах (как `baryon31`), спин каждого — 2 компоненты (всего 8):
  H = Σ E(p_i) + Σ_пар Σ_{a,b} (O_i^a O_j^b)† W(r_ij) (O_i^a O_j^b),  O^A = A(p), O^B = B(p) σ·p̂,  W = (σ/2)(r − K ā) — поле (−Δ)⁻² бесконечной решётки;
  вершина u†(p′)u(p) = A′A + B′B (σ·p̂′)(σ·p̂) — именно она связывает спин с движением (у тяжёлых B → 0, и это `baryon31`).
Расходящиеся константы самоэнергии (3·(C_F/2)V(0)) и пар (−(C_F/2)V(0) × 3, так как Σ O†O = 1) сокращаются точно — остаётся отсчёт от струны.
Состояния — по симметрии перестановок (P12, P13) и спину S²: Δ — симметричное пространство×спин со S = 3/2; N — смешанная симметрия со S = ½ (с изоспином ½ — полная симметрия).
Единицы: ā = 1; σ_s = (a√σ)² — натяжение мезонной струны (в `gap31` σ_g = σ_s / C_F)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.instruments31 import *   # приборы: ядро не трогают, подгонки нет (см. goldlab/instruments31.py)
from goldlab.instruments31 import quark_vacuum as vacuum, nucleon_build as build

import scipy.fft as sf
from scipy.sparse.linalg import LinearOperator, eigsh
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

W = int(os.environ.get('WORKERS', '2')); CF = 4 / 3


if __name__ == '__main__':
    T0 = time.time(); runs = [tuple(map(float, s.split(':'))) for s in os.environ.get('RUNS', '10:0.6').split(',')]; mq = float(os.environ.get('MQ', '0'))
    kk = int(os.environ.get('K', '12'))
    for Ng, asq in runs:
        Ng = int(Ng); sig = asq * asq; m = mq * asq
        F, T, Wr, c, E, sphi, cond, d = build(Ng, sig, m, int(os.environ.get('NV', '32')), bare=os.environ.get('BARE', '0') == '1')
        print('a√σ = %.2f, окно %d (L√σ = %.1f), m/√σ = %g: вакуум (решётка %s³) — невязка %.1e, конденсат на цвет %+.4f σ_g^{3/2}; одетый кварк E(0) = %.3f√σ, sinφ(0) = %.3f; E(p)/|p| при |p| ≈ π/2: %.3f   %.0f с'
              % (asq, Ng, Ng * asq, mq, os.environ.get('NV', '32'), d, cond / (sig / CF) ** 1.5, E[0, 0, 0] / asq, sphi[0, 0, 0], E[Ng // 4, 0, 0] / (math.pi / 2), time.time() - T0), flush=True)
        mv, sh = make_mv(Ng, F, T, Wr); n = int(np.prod(sh)); P12, P13 = perms(Ng)
        P23 = lambda X: P12(P13(P12(X))); C1 = lambda X: P12(P13(X)); C2 = lambda X: P13(P12(X))
        Psym = lambda X: (X + P12(X) + P13(X) + P23(X) + C1(X) + C2(X)) / 6; Pant = lambda X: (X - P12(X) - P13(X) - P23(X) + C1(X) + C2(X)) / 6
        Pmix = lambda X: X - Psym(X) - Pant(X); Lam = 20 * asq
        res = {}
        for name, Pr, kq in [('sym', Psym, 6), ('mix', Pmix, 6)]:
            def mvp(v, Pr=Pr):
                X = Pr(v.reshape(sh)); Y = mv(X.ravel()).reshape(sh) - Lam * X; return Pr(Y).ravel()
            w, U = eigsh(LinearOperator((n, n), matvec=mvp, dtype=np.complex64), k=kq, which='SA', tol=1e-6, ncv=24)
            o = np.argsort(w); w = w[o] + Lam - 3 * c; U = U[:, o]; lab = []
            for q in range(kq):
                X = U[:, q].reshape(sh).astype(np.complex128); X /= np.linalg.norm(X); lab.append((w[q] / asq, np.vdot(X, S2(X)).real))
            res[name] = lab
            print('   %s: уровни (в √σ, от струны; ⟨S²⟩): %s   %.0f с' % ('симметричные (Δ-сектор)' if name == 'sym' else 'смешанные (N-сектор)', '; '.join('%.4f (%.2f)' % x for x in lab), time.time() - T0), flush=True)
        D = [x for x in res['sym'] if x[1] > 2.5]; Nn = [x for x in res['mix'] if x[1] < 1.5]
        if D and Nn:
            print('   Δ (симм., S = 3/2): %.4f√σ; N (смеш., S = ½): %.4f√σ; Δ − N = %+.4f√σ (опыт: (1232 − 939) МэВ ≈ 0.67√σ при √σ = 0.44 ГэВ)' % (D[0][0], Nn[0][0], D[0][0] - Nn[0][0]), flush=True)
