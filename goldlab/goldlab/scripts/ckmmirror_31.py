"""§350: смешивание из зеркала (§349)? Если верх считает поколения от t, а низ от d, естественно ортогонализовать семейства с разных концов: верх — от тяжёлого (5917 → 245 → 13),
низ — от лёгкого (13 → 245 → 5917). Тогда даже при ровной части 10 (c = G) два ортонормальных базиса не совпадают — их перекрытие и есть кандидат на смешивание. Семейства — `fam3_31`."""
import os, sys, numpy as np, scipy.linalg as la
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fam3_31 as f
G = f.G; d = np.sqrt(np.diag(G)); print('перекрытия семейств (норм.): 5917–245 %.4f, 245–13 %.4f, 5917–13 %.4f' % (G[0, 1] / d[0] / d[1], G[1, 2] / d[1] / d[2], G[0, 2] / d[0] / d[2]))
def basis(order):
    P = np.eye(3)[:, order]; C = P @ la.inv(la.cholesky(P.T @ G @ P, lower=True)).T; out = np.zeros((3, 3))
    for i, k in enumerate(order): out[:, k] = C[:, i]
    return out
V = np.abs(basis([0, 1, 2]).T @ G @ basis([2, 1, 0]))
print('|V| из зеркала (верх t, c, u × низ b, s, d): tb %.3f, cs %.3f, ud %.3f | cb %.3f, us %.3f, ub %.4f, td %.4f' % (V[0, 0], V[1, 1], V[2, 2], V[1, 0], V[2, 1], V[2, 0], V[0, 2]))
print('опыт: tb 0.999, cs 0.973, ud 0.974 | cb 0.041, us 0.225, ub 0.0037, td 0.0086')
print('смешивание из зеркала: готово')
