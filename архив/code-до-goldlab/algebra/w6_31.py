"""W6: второй конденсат, делающий правое поле тени тяжёлым (журнал `track31-doc` §76).
§70: тень x* (бидублет) ломает SU(2)_A × SU(2)_B лишь до векторной SU(2); для V − A нужен конденсат, различающий A и B — тройка одной половины (как Δ_R): самодуальная или
антисамодуальная 2-форма в тени. Естественные 2-формы тени у события есть: ω* = d₁* ∧ d₂* из теней двух его самых коротких связей в прошлое. Проверяем: (1) их само- и антисамодуальные
части в среднем одинаковы (ядро P-симметрично — §43, §58) ⇒ такой конденсат дал бы W_A и W_B одинаковые массы; (2) отражение P переводит одну часть в другую точно.
Вывод о W6: выбрать, какая половина тяжелее, ядро не может — нужен P-нечётный выбор (условие мира)."""
import os, sys, math, itertools, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from holo31 import gen31
from w1_31 import hodge
from scipy.stats import ks_2samp

if __name__ == '__main__':
    rho = 2.0; H = 10.0; r = (25 * rho / (math.pi ** 2 / 2)) ** 0.25; X, S, A, B = gen31(H, r); n = len(X)
    d = X[None, :, :] - X[:, None, :]; C = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12); tau2 = d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1); del d
    Cf = C.astype(np.float32); Lk = C & ((Cf @ Cf) < 0.5); del Cf
    idx = list(itertools.combinations(range(4), 2)); He = hodge(idx, [1, 1, 1, 1]); Pp = (np.eye(6) + He) / 2; Pm = (np.eye(6) - He) / 2
    inner = np.nonzero(np.abs(X[:, 0]) + np.linalg.norm(X[:, 1:], axis=1) <= H / 2 - 1.0)[0]; sp, sm, sp_P, sm_P = [], [], [], []
    Pref = np.diag([1, -1, 1, 1.0])                                                           # отражение оси x в тени
    for j in inner:
        past = np.nonzero(Lk[:, j])[0]
        if len(past) < 2: continue
        o = past[np.argsort(tau2[past, j])][:2]; d1 = S[j] - S[o[0]]; d2 = S[j] - S[o[1]]
        F = np.outer(d1, d2) - np.outer(d2, d1); v = np.array([F[a, b] for a, b in idx])
        sp.append(np.linalg.norm(Pp @ v)); sm.append(np.linalg.norm(Pm @ v))
        FP = Pref @ F @ Pref.T; vP = np.array([FP[a, b] for a, b in idx]); sp_P.append(np.linalg.norm(Pp @ vP)); sm_P.append(np.linalg.norm(Pm @ vP))
    sp, sm, sp_P, sm_P = map(np.array, (sp, sm, sp_P, sm_P))
    # простая 2-форма: |ω₊| = |ω₋| поштучно; поэтому берём и сумму по двум парам (непростая форма) — 4 кратчайшие связи
    sp2, sm2 = [], []
    for j in inner:
        past = np.nonzero(Lk[:, j])[0]
        if len(past) < 4: continue
        o = past[np.argsort(tau2[past, j])][:4]; D = [S[j] - S[k] for k in o]
        F = np.outer(D[0], D[1]) - np.outer(D[1], D[0]) + np.outer(D[2], D[3]) - np.outer(D[3], D[2]); v = np.array([F[a, b] for a, b in idx])
        sp2.append(np.linalg.norm(Pp @ v)); sm2.append(np.linalg.norm(Pm @ v))
    sp2, sm2 = np.array(sp2), np.array(sm2); ks = ks_2samp(sp2, sm2)
    print('W6-1. 2-форма тени из двух кратчайших связей (простая): |ω₊| − |ω₋| поштучно ≤ %.1e (у простой формы части равны всегда); непростая (две пары из 4 кратчайших связей, %d событий): '
          '⟨|ω₊|⟩ = %.4f, ⟨|ω₋|⟩ = %.4f, разность %.4f ± %.4f, проверка Колмогорова — Смирнова p = %.2f → в среднем одинаковы' % (np.abs(sp - sm).max(), len(sp2), sp2.mean(), sm2.mean(),
          (sp2 - sm2).mean(), (sp2 - sm2).std() / math.sqrt(len(sp2)), ks.pvalue), flush=True)
    print('W6-2. отражение P в тени переводит |ω₊| ↔ |ω₋| точно (невязка %.1e) → любой конденсат из таких форм даёт W_A и W_B одинаковые массы; выбрать, какая половина тяжелее, ядро не может — '
          'нужен P-нечётный выбор (условие мира, как и выбор левизны §58–59)' % max(np.abs(sp - sm_P).max(), np.abs(sm - sp_P).max()), flush=True)
