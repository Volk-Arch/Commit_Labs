"""Профиль Хиггса дальше (журнал `track31-doc` §241): не только самое выгодное морю направление частей 10 и 15, а несколько первых (по восприимчивости моря, без среднего), из `work/bitshelf.npz`
(`bitshelf_31`). Для каждой пары (профиль 10 № i, профиль 15 № j): отношение «15 к 10» по полкам λ_k (отдельно для каждого канала) и — есть ли одно
отношение амплитуд x, дающее лептон/кварк = 1, 3, 1/3 на полках 0, 1, 2 (Дж. — Я.). Выигрыш моря пары — сумма собственных значений (насколько профиль «естественен»)."""
import os, numpy as np, scipy.linalg as la
_D = os.path.dirname(os.path.abspath(__file__)); z = np.load(os.path.join(_D, '..', '..', 'work', 'bitshelf.npz'))
cnt = z['cnt']; T = len(cnt); NE = int(os.environ.get('NE', '5'))
def modes(chi):
    Wn = np.diag(1 / np.sqrt(cnt)); A = Wn @ chi @ Wn; v0 = np.sqrt(cnt) / np.sqrt(cnt.sum()); Pm = np.eye(T) - np.outer(v0, v0)
    ev, EV = la.eigh(Pm @ A @ Pm); o = np.argsort(-ev); return ev[o][:NE], (Wn @ EV[:, o])[:, :NE]
e10, C10 = modes(z['chi10']); e15, C15 = modes(z['chi15'])
print('выигрыш моря (на Σf² = 1), первые %d профилей без среднего: 10 — %s; 15 — %s' % (NE, ' '.join('%.3f' % x for x in e10), ' '.join('%.3f' % x for x in e15)))
yt = z['ytype']; o = np.argsort(yt)
for nm, C in (('10', C10), ('15', C15)):
    for i in range(min(3, NE)):
        print('  профиль %s №%d по глубине (|y′|² от центра): %s' % (nm, i + 1, ' '.join('%+.2f' % (C[t, i] / np.abs(C[:, i]).max()) for t in o)))
tgt = np.log([1, 3, 1 / 3]); xs = np.concatenate([-np.logspace(-2.5, 2.5, 1500), np.logspace(-2.5, 2.5, 1500)]); rows = []
def sorts(B):                                                                             # лептон — одно значение (×2 по киральностям), кварк — три одинаковых (×6)
    sv = np.sort(la.svdvals(B)); 
    for v in sv:
        if (np.abs(sv - v) <= 1e-6 * max(sv.max(), 1e-300) + 1e-3 * v).sum() >= 6: q = v; break
    else: q = np.median(sv)
    far = sv[np.abs(sv - q) > 1e-3 * max(q, 1e-300)]; l = far.mean() if len(far) else q; return l, q
def pure(c, nm):                                                                         # лептон/кварк одного канала (профиль c) по полкам 0, 1, 2, точка
    return np.array([(lambda lq: lq[0] / max(lq[1], 1e-300))(sorts(np.tensordot(c, z['B%s_%d' % (nm, k)], 1))) for k in range(4)])
for nm, C in (('10', C10), ('15', C15)):
    for i in range(NE): print('  только канал %s, профиль №%d: лептон/кварк по полкам 0, 1, 2, точка = %s' % (nm, i + 1, ' '.join('%.3f' % v for v in pure(C[:, i], nm))))
for i in range(NE):
    for j in range(NE):
        best = None
        B10s = [np.tensordot(C10[:, i], z['B10_%d' % k], 1) for k in range(3)]; B15s = [np.tensordot(C15[:, j], z['B15_%d' % k], 1) for k in range(3)]
        for x in xs:
            R = []
            for k in range(3):
                l, q = sorts(B10s[k] + x * B15s[k]); R.append(l / max(q, 1e-300))
            err = np.abs(np.log(np.array(R)) - tgt).max()
            if best is None or err < best[0]: best = (err, x, R)
        rows.append((np.exp(best[0]), i + 1, j + 1, best[1], best[2], e10[i] + e15[j]))
rows.sort(key=lambda q: q[0])
print('пары профилей (10 №i, 15 №j): лучшее отношение амплитуд x и лептон/кварк на полках 0, 1, 2; промах против 1, 3, 1/3; сила узора s = ln(лк_1)/ln 3 и ln(лк_2)/ln(1/3):')
for err, i, j, x, R, w in rows[:12]:
    print('  10 №%d × 15 №%d (выигрыш %.3f): x = %+.3g ⇒ %s; промах ×%.2f; s = %.2f, %.2f' % (i, j, w, x, ' '.join('%.3f' % v for v in R), err, np.log(R[1]) / np.log(3), np.log(R[2]) / np.log(1 / 3)))
r11 = [q for q in rows if q[1] == 1 and q[2] == 1][0]; print('  самая выгодная пара (10 №1 × 15 №1): x = %+.3g ⇒ %s; промах ×%.2f' % (r11[3], ' '.join('%.3f' % v for v in r11[4]), r11[0]))
print('профиль Хиггса: готово')
