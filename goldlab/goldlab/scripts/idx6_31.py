"""К7з: защищены ли лёгкие моды — индекс (спектральный поток) тонкого оператора H(M) = H₀ − M·Γ₇ − ε·спаривание на шести осях (журнал `track31-doc` §151).
Нуль-точки H(M) — вещественные собственные числа Γ₇(H₀ − ε·V) (приём «пучка», §140); у нуль-моды v наклон dλ/dM = −⟨v|Γ₇|v⟩ (Гельман — Фейнман) — знак ветви:
«вверх» (+) или «вниз» (−). Индекс до M: I(M) = Σ знаков нуль-точек ниже M — число безмассовых киральных мод, которые дала бы стенка (кинк массы в добавочной координате)
при этом M; если I = 0, моды вектороподобны и безмассовы только по настройке (их массу ничто не запрещает). Для кратных нулей знаки — собственные числа −N†Γ₇N на
ортонормированном базисе нуль-пространства. Печать: I(M) на сетке M, по видам тройки, без потока и с потоком B (фазы Пайерлса, как `flux6_31`)."""
import os, sys, time, numpy as np, scipy.linalg as la, scipy.sparse as sp
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
src = open(os.path.join(_D, 'flux6_31.py'), encoding='utf-8').read().split('# нуль-точки по секторам')[0]
exec(src)
def species(kk):
    s = [j for j in range(3) if kk[j] in (3, 5)]
    return s[0] if len(s) == 1 else -1
cr = []                                                                                   # (M, знак, вид)
for kk, (h0, g7, vp) in blk.items():
    Hs = h0 - eb * vp; A = g7 @ Hs; ev, V = la.eig(A)
    re_ = [i for i in range(len(ev)) if abs(ev[i].imag) < 1e-6 * max(1, abs(ev[i].real))]
    re_.sort(key=lambda i: ev[i].real); grp = []
    for i in re_:
        if grp and ev[i].real - ev[grp[-1][-1]].real < 1e-5: grp[-1].append(i)
        else: grp.append([i])
    for g in grp:
        N, _ = la.qr(V[:, g], mode='economic'); s_ = np.linalg.eigvalsh(-(N.conj().T @ g7 @ N))
        Mv = float(np.mean(ev[g].real)); res = np.abs(Hs @ N - Mv * (g7 @ N)).max()
        for x in s_: cr.append((Mv, int(np.sign(x)), species(kk), res, x))
cr.sort()
np.save(os.path.join(_D, '..', '..', 'work', 'idx6_%s.npy' % '_'.join('%g' % b for b in BFL)), np.array([(c[0], c[1], c[2], c[4]) for c in cr]))
Ms = np.array([c[0] for c in cr]); Sg = np.array([c[1] for c in cr]); Sp = np.array([c[2] for c in cr])
print('B = %s: нуль-точек всего %d (вверх %d, вниз %d); наибольшая невязка %.1e; полный индекс Σзнаков = %d   %.0f с'
      % (BFL, len(cr), (Sg > 0).sum(), (Sg < 0).sum(), max(c[3] for c in cr), Sg.sum(), time.time() - T0), flush=True)
for M in [float(x) for x in os.environ.get('MG', '1,2,3,4,4.5,5,5.5,6,8,10,11,11.5,12,12.5,14,18,25').split(',')]:
    sel = Ms < M; per = [int(Sg[sel & (Sp == j)].sum()) for j in range(3)]
    print('  M = %5.2f: I = %+d (вверх %d, вниз %d); по видам тройки %s' % (M, Sg[sel].sum(), (Sg[sel] > 0).sum(), (Sg[sel] < 0).sum(), per), flush=True)
for lo, hi in ((4.0, 5.6), (11.3, 12.2)):
    sel = (Ms > lo) & (Ms < hi)
    print('  окно (%.1f, %.1f): нуль-точек %d, вверх %d, вниз %d, сумма %+d' % (lo, hi, sel.sum(), (Sg[sel] > 0).sum(), (Sg[sel] < 0).sum(), Sg[sel].sum()), flush=True)
print('К7з-итог. B = %s: полный индекс %d; в окне тройки сумма знаков %+d' % (BFL, Sg.sum(), Sg[(Ms > 11.3) & (Ms < 12.2)].sum()))
