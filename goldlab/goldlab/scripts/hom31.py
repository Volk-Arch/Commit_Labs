"""Трек 3+1, обмен частицами: опыт Хонга — Оу — Манделя на прямой решётки счёта (журнал `track31-doc` §27; `instruments31.line_packet`).
Две одинаковые частицы летят навстречу на делитель (барьер с прохождением ½ — условие опыта, высота подбирается по прохождению одной частицы, не по ответу).
Без взаимодействия двухчастичная волна — симметризованное произведение одночастичных: бозоны (+) слипаются — оба уходят в одну сторону, совпадений нет
(провал ХОМ); фермионы (−) всегда расходятся; различимые — совпадения |T|⁴ + |R|⁴ ≈ ½. Сдвиг одной частицы по времени прихода (задержка) — кривая провала.
Эталон — та же решётка: совпадения различимых и перекрытие пакетов; для монохроматики P_c = |T|⁴ + |R|⁴ ∓ 2|T|²|R|²."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
from goldlab.physics.lattice_qm import line_packet
def probs(uA, uB, x, sign):
    """P(обе слева), P(обе справа), P(по одной) для ψ = uA⊗uB + sign·uB⊗uA (sign = 0 — различимые)."""
    L, R = x < 0, x >= 0
    if sign == 0:
        a, b = (np.abs(uA) ** 2), (np.abs(uB) ** 2); nA, nB = a.sum(), b.sum()
        pLL = a[L].sum() * b[L].sum(); pRR = a[R].sum() * b[R].sum(); return pLL / nA / nB, pRR / nA / nB, 1 - (pLL + pRR) / nA / nB
    def blk(P, Q):  # ∫_P∫_Q |uA(x1)uB(x2) + s uB(x1)uA(x2)|²
        aa = (np.abs(uA[P]) ** 2).sum() * (np.abs(uB[Q]) ** 2).sum() + (np.abs(uB[P]) ** 2).sum() * (np.abs(uA[Q]) ** 2).sum()
        cr = 2 * sign * (np.vdot(uB[P], uA[P]) * np.vdot(uA[Q], uB[Q])).real; return aa + cr
    tot = blk(np.ones_like(L), np.ones_like(L)); return blk(L, L) / tot, blk(R, R) / tot, (blk(L, R) + blk(R, L)) / tot

if __name__ == '__main__':
    T0 = time.time(); N, m, k0, s, wb, x0, t = 2048, 1.0, 1.0, 20.0, 2, 200.0, 400.0
    def T_of(Vb):
        x, u = line_packet(N, m, Vb, wb, -x0, k0, s, t); return (np.abs(u[x >= 0]) ** 2).sum()
    lo, hi = 0.1, 3.0
    for _ in range(30):
        mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if T_of(mid) > 0.5 else (lo, mid)
    Vb = 0.5 * (lo + hi); Tp = T_of(Vb)
    print('делитель: барьер ширины %d ā, высота %.4f — прохождение пакета %.4f (условие опыта: ½)   %.0f с' % (wb, Vb, Tp, time.time() - T0), flush=True)
    rows = []
    for dl in [float(v) for v in os.environ.get('DELAYS', '-80,-60,-40,-30,-20,-10,0,10,20,30,40,60,80').split(',')]:
        x, uA = line_packet(N, m, Vb, wb, -x0, k0, s, t); _, uB = line_packet(N, m, Vb, wb, x0 + dl, -k0, s, t)     # задержка — B стартует дальше на dl
        pb = probs(uA, uB, x, +1); pf = probs(uA, uB, x, -1); pd = probs(uA, uB, x, 0); rows.append((dl, pb[2], pf[2], pd[2], pb[0], pb[1]))
        ov = math.exp(-dl * dl / (4 * s * s)); print('задержка %+5.0f ā: совпадения — бозоны %.4f (½(1 − e^{−Δ²/4σ²}) = %.4f), фермионы %.4f (%.4f), различимые %.4f; бозоны: обе слева %.3f, обе справа %.3f'
              % (dl, pb[2], 0.5 * (1 - ov), pf[2], 0.5 * (1 + ov), pd[2], pb[0], pb[1]), flush=True)
    r0 = [r for r in rows if r[0] == 0][0]; mono = (Tp ** 2 + (1 - Tp) ** 2)
    print('== при одновременном приходе: бозоны %.4f (провал ХОМ → 0), фермионы %.4f (→ 1), различимые %.4f (|T|⁴ + |R|⁴ = %.4f); вдали от нуля все три → различимые   %.0f с'
          % (r0[1], r0[2], r0[3], mono, time.time() - T0), flush=True)
    if os.environ.get('VOLSAVE'):
        ts = np.linspace(0, t, 48); _, _, SA = line_packet(N, m, Vb, wb, -x0, k0, s, t, snaps=list(ts)); _, _, SB = line_packet(N, m, Vb, wb, x0, -k0, s, t, snaps=list(ts))
        sl = slice(N // 2 - 320, N // 2 + 320, 4); fr = []
        for a_, b_ in zip(SA, SB): fr.append(np.stack([np.abs(np.outer(a_[sl], b_[sl]) + sg * np.outer(b_[sl], a_[sl])) ** 2 for sg in (+1, -1)]))
        fr = np.array(fr, dtype=np.float32)                                                       # [t, статистика, x1, x2]
        np.savez_compressed(os.environ['VOLSAVE'], rows=np.array(rows), frames=fr[::6], st=np.moveaxis(fr, 0, -1), ts=ts[::6], T=Tp)
