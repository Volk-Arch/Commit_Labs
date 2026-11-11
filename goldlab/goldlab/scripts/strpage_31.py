"""Данные для панели «Струна и её разрыв» на странице песочницы (§364, §367): work/strings.json.
U(1) — модель Швингера полным счётом (`schwed_31`, N = 20, ā = 0.6, m/g = 0.3): V(d) и заряд моря по узлам для каждого d; SU(2), SU(3) — цвет полным счётом (`qcd11_31`):
V(d), ⟨Q_q·Q_q̄⟩, ⟨Q_q·Q_рядом⟩ и профиль ⟨Q_q·Q_k⟩. Масса Швингера — таблица прогона §364 (DMRG до N = 64, `schwmps_31`). Готовые данные цвета можно подать: QCD_JSON=путь; SU(3) на длинном срезе — QCDMPS_JSON=путь (`qcdmps_31`, §369)."""
import os, sys, json, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
from schwed_31 import hamiltonian, low, fib_lengths
OUT = os.path.join(_D, '..', '..', 'work', 'strings.json')
def schwinger(N=20, abar=0.6, m=0.3):
    res = {}
    for cr in (False, True):
        H0, bits = hamiltonian(N, abar, m, cr); e0, v0 = low(H0, 1); qn = bits - (1 - (-1) ** np.arange(N)) / 2
        q0 = ((np.abs(v0[:, 0]) ** 2)[:, None] * qn).sum(0); a = fib_lengths(N - 1, abar) if cr else np.full(N - 1, abar); x = np.concatenate([[0], np.cumsum(a)])
        pts = []
        for d in range(2, N - 3, 2):
            i = N // 2 - d // 2; ext = np.zeros(N - 1); ext[i:i + d] = 1.0
            H, _ = hamiltonian(N, abar, m, cr, ext); e, v = low(H, 1); q = ((np.abs(v[:, 0]) ** 2)[:, None] * qn).sum(0) - q0
            pts.append(dict(d=float(a[i:i + d].sum()), V=float(e[0] - e0[0]), i=int(i), j=int(i + d), q=[round(float(t), 4) for t in q], cloud=float(q[max(0, i - 3):i + 1].sum())))
        res['crystal' if cr else 'uniform'] = dict(N=N, abar=abar, m=m, x=[round(float(t), 4) for t in x], pts=pts)
    return res
if __name__ == '__main__':
    out = dict(U1=schwinger())
    out['gap'] = dict(exact=1 / np.pi ** .5, abar=[1.0, 0.7, 0.5, 0.35], uniform=[0.7847, 0.7166, 0.6737, 0.6425], crystal=[0.9074, 0.8218, 0.7550, 0.7097],
                      lim=dict(uniform=0.568, crystal=0.596), ref='§364, schwmps_31: DMRG, N = 32, 48, 64 ⇒ N → ∞')
    qj = os.environ.get('QCD_JSON')
    if qj: q = json.load(open(qj))
    else:
        from qcd11_31 import string, fit_sigma, CF
        q = {}
        for Nc, S in ((2, 10), (3, 6)):
            for cr in (False, True):
                r = string(Nc, S, 1.0, 0.2, cr, range(1, S - 1), prof=True); q['SU%d_%s' % (Nc, 'crystal' if cr else 'uniform')] = dict(S=S, abar=1.0, m=0.2, CF=CF[Nc], sigma=fit_sigma(r), pts=r)
    mj = os.environ.get('QCDMPS_JSON')                                                       # SU(3) на длинном срезе тензорными цепочками (qcdmps_31, §369) — вместо 6 событий
    if mj: q.update(json.load(open(mj)))
    for Nc in (2, 3):
        out['SU%d' % Nc] = {}
        for md in ('uniform', 'crystal'):
            blk = q['SU%d_%s' % (Nc, md)]; a = fib_lengths(blk['S'] - 1, blk['abar']) if md == 'crystal' else np.full(blk['S'] - 1, blk['abar'])
            blk['x'] = [round(float(t), 4) for t in np.concatenate([[0], np.cumsum(a)])]; out['SU%d' % Nc][md] = blk
    os.makedirs(os.path.dirname(OUT), exist_ok=True); json.dump(out, open(OUT, 'w'), ensure_ascii=False); print('панель струны:', os.path.abspath(OUT), os.path.getsize(OUT), 'байт')
