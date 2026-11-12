"""Главный вопрос, шаг 1а: видит ли порядок классы по модулю 2 — держат ли его шаги частицу в «тройке» (журнал `track31-doc` §39).
§38: классы разности событий по модулю 2 (F₄⁴, 256), множество L = {0, u, τu, τ²u}, u = (1, τ², τ², τ²) — Лоренц-инвариантно (бусты и повороты переводят L в себя), это группа
(Клейна, 4 элемента), Z₃ инфляции ×τ переставляет три ненулевых. Если шаги самого порядка (связи — пары без событий между; или все отношения) предпочитают разности из L,
частица сама остаётся в 4 подкристаллах «начало + L». Проверка на мире ядра (ромб — причинно выпуклый, счёты интервалов точные):
 1. доля связей и отношений с разностью в L (случайно — 4/256 = 1.6 %), в нуле (1/256), топ классов;
 2. чётность счёта интервала (сколько событий между) против класса разности — «знает» ли порядок класс по модулю 2;
 3. то же отдельно по орбитам Лоренца классов (20 орбит)."""
import os, sys, math, itertools, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab import worlds as Wd
TAU = (1 + 5 ** .5) / 2

def coeffs(x):
    b = np.round((x - np.round(x)) / 1.0)                                            # заготовка; ниже — честный поиск a + bτ = x
    out = np.zeros(x.shape + (2,), int)
    for bb in range(-80, 81):
        aa = np.round(x - bb * TAU); ok = np.abs(aa + bb * TAU - x) < 1e-7
        out[ok, 0] = aa[ok]; out[ok, 1] = bb
    return out

if __name__ == '__main__':
    H = float(os.environ.get('HW', '9')); rho = float(os.environ.get('RHO', '4'))
    w = Wd.gold31(rho, 'diamond', H=H); X = w.X.copy(); X[:, 0] /= math.sqrt(TAU); n = len(X)
    Cf = coeffs(X) % 2                                                               # (событие, ось, (a, b)) по модулю 2
    code = (Cf[..., 0] + 2 * Cf[..., 1])                                             # элемент F₄ как число 0..3: 0, 1, τ (2), τ+1 (3); сложение = XOR
    Xs = w.X; d = Xs[None, :, :] - Xs[:, None, :]; C = (d[..., 0] > 0) & (d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1) > 1e-12)
    N = (C.astype(np.float32) @ C.astype(np.float32)); link = C & (N < 0.5)
    D = code[None, :, :] ^ code[:, None, :]                                          # класс разности (по осям)
    Dk = D[..., 0] * 64 + D[..., 1] * 16 + D[..., 2] * 4 + D[..., 3]               # номер класса 0..255
    u = (1, 3, 3, 3); mulT = {0: 0, 1: 2, 2: 3, 3: 1}                               # u = (1, τ², τ², τ²); умножение на τ: 1 → τ → τ+1 → 1
    tu = tuple(mulT[k] for k in u); t2u = tuple(mulT[k] for k in tu)
    Lset = {0, sum(k * 4 ** (3 - i) for i, k in enumerate(u)), sum(k * 4 ** (3 - i) for i, k in enumerate(tu)), sum(k * 4 ** (3 - i) for i, k in enumerate(t2u))}
    inL = np.isin(Dk, list(Lset))
    nl, nr = link.sum(), C.sum()
    print('мир ядра ρ = %g, ромб H = %g: событий %d, отношений %d, связей %d (%.1f на событие)' % (rho, H, n, nr, nl, nl / n), flush=True)
    print('1. доля с разностью в L (случайно 4/256 = %.4f): связи %.4f, все отношения %.4f; разность ≡ 0 (случайно %.4f): связи %.4f, отношения %.4f'
          % (4 / 256, inL[link].mean(), inL[C].mean(), 1 / 256, (Dk[link] == 0).mean(), (Dk[C] == 0).mean()), flush=True)
    h = np.bincount(Dk[link], minlength=256) / nl; top = np.argsort(h)[::-1][:6]
    print('   классы разности у связей — самые частые: %s (равномерно было бы %.4f); наименьшая доля %.4f' % (', '.join('%d: %.4f%s' % (k, h[k], ' (L)' if k in Lset else '') for k in top), 1 / 256, h.min()), flush=True)
    par = (np.round(N) % 2 == 0)
    print('2. чётность счёта интервала: P(чётно | разность в L) = %.3f, P(чётно | не в L) = %.3f; P(чётно | ≡ 0) = %.3f (по всем отношениям)'
          % (par[C & inL].mean(), par[C & ~inL].mean(), par[C & (Dk == 0)].mean()), flush=True)
    ent = lambda p: -(p[p > 0] * np.log2(p[p > 0])).sum()
    pc = np.bincount(Dk[C], minlength=256) / nr; pe = np.array([np.bincount(Dk[C & par], minlength=256), np.bincount(Dk[C & ~par], minlength=256)]) / nr
    mi = ent(pc) + ent(pe.sum(1)) - ent(pe.ravel())
    print('   взаимная информация «класс разности ↔ чётность счёта»: %.4f бит (0 — порядок класс не видит; при полном знании — до 1 бита)' % mi, flush=True)
    # 3. по длине связи (собственное время): самые короткие связи — ближайший слой (как в §35)
    tau_p = np.sqrt(np.maximum(d[..., 0] ** 2 - (d[..., 1:] ** 2).sum(-1), 0))
    tl = tau_p[link]; kl = Dk[link]; L_l = inL[link]; qs = np.quantile(tl, [0, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0])
    print('3. связи по собственному времени (квантили %s):' % ' '.join('%.2f' % q for q in qs), flush=True)
    for a_, b_ in zip(qs[:-1], qs[1:]):
        m = (tl >= a_) & (tl <= b_ + 1e-12); hh = np.bincount(kl[m], minlength=256); tk = np.argsort(hh)[::-1][:3]
        print('   τ ∈ [%.2f, %.2f]: связей %d, в L %.3f; главные классы %s' % (a_, b_, m.sum(), L_l[m].mean(), ', '.join('%d%s %.2f' % (k, '(L)' if k in Lset else '', hh[k] / m.sum()) for k in tk)), flush=True)
    # самые короткие связи: какие это векторы
    mshort = link & (tau_p <= qs[1] + 1e-12); ii, jj = np.nonzero(mshort); vv = np.round(d[ii, jj], 3)
    uv, cnt = np.unique(np.abs(vv), axis=0, return_counts=True); o = np.argsort(cnt)[::-1][:4]
    print('   самые короткие связи (2 %%): |Δ| = %s' % '; '.join('(%s) ×%d' % (', '.join('%.3f' % x for x in uv[k]), cnt[k]) for k in o), flush=True)
