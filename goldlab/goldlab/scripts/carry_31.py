"""Ц7: что переносит бегущая частица как тонкое состояние (журнал `track31-doc` §267; вопрос М2; адрес другой сессии: «мягкость первой ступени — в том, что несёт ветвь»).
Оценка массы слоя k первого порядка (как `ladder4_31`): события с тенью x′ равномерно в D-шаре, на событии мир w(x′) и блок спаривания B(w, t) = Φ_wᴴ(f_t ⊗ U)Φ_w* (t = r_k² − |x′|²).
Кандидаты переносимого состояния:
  E1 — лучшее состояние своего семейства на каждом событии отдельно (‖B‖ по событиям, как §257: «своё семейство»);
  E2[P] — одно общее состояние мира P, перенесённое на событие проекцией на семейство события: ψ_w = Φ_w O_w b, O_w = Φ_wᴴΦ_P; масса — ‖∫ O_wᴴ B O_w* ‖ (когерентно);
  E3[P] — то же, но перенос без потери амплитуды (полярная часть O_w).
Сверка с настоящими ветвями 1 + 6 и 2 + 6 (§254–256, §267): какое правило переноса читает ветвь; затем — что оно даёт в 4 + 6."""
import os, sys, time, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D); T0 = time.time()
from k10_31 import thin_set_r, r_of_rho
TAU = (1 + 5 ** 0.5) / 2; R0 = r_of_rho(0.24); R2 = R0 * R0; WK = os.path.join(_D, '..', '..', 'work')
_, c, cp, I, _ = thin_set_r(R0, k=6, rax=R0); y2 = (cp[I] ** 2).sum(1)
sh = sorted(set(np.round(y2, 9))); NW = len(sh)
BU = np.load(os.path.join(WK, 'ladder4_BU.npy'))                                          # (w, s, 8, 8): своё семейство, оболочка s
PH = [np.load(os.path.join(WK, 'transport_w%02d_N1.npz' % w))['P'] for w in range(NW)]
msz = {int((y2 < sh[w] + 1e-9).sum()): w for w in range(NW)}
def world_of(rb2): return max([i for i in range(NW) if sh[i] < rb2], default=-1)
def Ow(P, polar=False):
    out = []
    for w in range(NW):
        O = np.einsum('lam,lan->mn', PH[w].conj(), PH[P])
        if polar: u, s_, vh = la.svd(O); O = u @ vh
        out.append(O)
    return out
def ladder(D, mode, kind, O=None, K=4, nr=3000):
    rr = (np.arange(nr) + 0.5) / nr * R0; out = []
    for k in range(K):
        rk2 = R2 * TAU ** (-2 * k); tot = 0.0 if kind == 'E1' else np.zeros((8, 8), complex)
        for r in rr:
            w = world_of(R2 - r * r); t = rk2 - r * r
            if w < 0 or t <= 0: continue
            cf = np.array([(1.0 if sh[s] < t else 0.0) if mode == 'ind' else max(t - sh[s], 0.0) for s in range(w + 1)])
            Bm = np.tensordot(cf, BU[w, :w + 1], 1); wt = r ** (D - 1) if D > 0 else 1.0
            if kind == 'E1': tot += wt * la.svdvals(Bm).max()
            else: tot = tot + wt * (O[w].conj().T @ Bm @ O[w].conj())
        out.append(tot if kind == 'E1' else la.svdvals(tot).max())
    out = np.array(out); return out / out[0]
REF = {(1, 'ind'): '1 : 4.4e-2 : 4.4e-4 : 2.5e-5', (1, 'dep'): '1 : 1.0e-2 : 5.7e-5 : 3.1e-6', (2, 'dep'): '1 : 3.4e-3 : 1.5e-5 : 8.2e-7',
       (2, 'ind'): os.environ.get('REF2IND', '(см. `stops2d_31`, PROF=ind)')}
OS = {('E2', m_): Ow(msz[m_]) for m_ in (5917, 245, 13)}; OS.update({('E3', m_): Ow(msz[m_], True) for m_ in (5917, 245, 13)})
fmt = lambda a: ' : '.join('%.1e' % x for x in a)
for D, mode in ((1, 'ind'), (1, 'dep'), (2, 'ind'), (2, 'dep'), (4, 'ind'), (4, 'dep')):
    print('D = %d, %s (ветвь: %s):' % (D, 'правило Джонстона' if mode == 'ind' else 'вес по глубине', REF.get((D, mode), 'не считали')), flush=True)
    a = ladder(D, mode, 'E1'); print('   E1 своё семейство:              %s  (шаги ×%.0f, ×%.0f)' % (fmt(a), a[0] / a[1], a[1] / a[2]), flush=True)
    for (kd, m_), O in OS.items():
        a = ladder(D, mode, kd, O); print('   %s мира %4d %-18s %s  (шаги ×%.0f, ×%.0f)' % (kd, m_, '(проекция)' if kd == 'E2' else '(без потерь)', fmt(a), a[0] / a[1], a[1] / a[2]), flush=True)
print('что переносит частица: готово   %.0f с' % (time.time() - T0))
