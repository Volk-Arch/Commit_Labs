"""§439: почему нить натяжения (счёт несравнимых событий) есть у цвета и нет у заряда. Правило канона 06 / §412: множитель счёта несравнимых событий — «обмен метки на любую
минус след». Здесь он строится прямо как оператор на парах меток для N = 1 (заряд: одна метка), 2, 3, 4 и сравнивается с числами §412 (белая 1, цветная −1/8, два кварка 1/2).
Сигнальная часть (счёт событий в прошлом конусе — Кулон) несёт полный заряд Q₁Q₂, в том числе след, и есть у всех."""
import numpy as np
def factors(N):
    I = np.eye(N); E = lambda a, b: np.outer(I[a], I[b])
    K = sum(np.kron(E(a, b), E(a, b)) for a in range(N) for b in range(N))          # кварк–антикварк: метка a ā переходит в b b̄ (обмен «с любой на любую»)
    P = sum(np.kron(E(a, b), E(b, a)) for a in range(N) for b in range(N))          # кварк–кварк: перестановка меток
    Kq, Pq = K - np.eye(N * N) / N, P - np.eye(N * N) / N                          # минус след
    white = np.array([1.0 if i // N == i % N else 0.0 for i in range(N * N)]) / np.sqrt(N)
    w = white @ Kq @ white
    ev = np.linalg.eigvalsh(Kq)
    eq = np.linalg.eigvalsh(Pq); anti = eq.min()
    return w, (ev[np.abs(ev - w) > 1e-9].mean() if N > 1 else 0.0), anti
if __name__ == '__main__':
    for N, nm in ((1, 'заряд (одна метка)'), (2, 'две метки'), (3, 'цвет'), (4, 'цвет + лептон (SU(4) целая)')):
        w, c, a = factors(N)
        if abs(w) < 1e-12: print('N = %d, %-28s: множитель белой пары %.3g — счёт несравнимых событий выключен, нити нет' % (N, nm, w)); continue
        print('N = %d, %-28s: белая пара 1, цветная %.4g, два кварка (антисимм.) %.4g' % (N, nm, c / w, -a / w))
    print('метки и нить: готово')
