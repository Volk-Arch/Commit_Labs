"""«Двойной кристалл» — проверка идеи (журнал `track31-doc` §69).
Идея (другая ИИ): цвет живёт в отдельной, второй структуре — прямое произведение «мир × внутреннее» (теорема Коулмена — Мандулы: внутренние симметрии перестановочны с Пуанкаре).
Точная версия в языке §60–61: у золотого кристалла внутреннее пространство — тень R⁴ с круглым окном, ориентация ненаблюдаема ⇒ SO(4) = SU(2) × SU(2) (2 бита, слабое);
второй «кристалл» — ещё одно внутреннее пространство R⁶ с круглым окном ⇒ SO(6) = SU(4) (3 бита, Пати — Салам: лептон — четвёртый цвет). Проверяем точно:
 1. киральный спинор SO(6) = 4 = 1 + 3 (лептон + три цвета) с зарядом B − L = −1 и +1/3 из битов;
 2. R⁴ ⊕ R⁶ = R¹⁰: 16 спинора SO(10) = (2, 1; 4) ⊕ (1, 2; 4̄) по SU(2) × SU(2) × SU(4) — одно поколение (Пати — Салам), ручность связана правилом чётности;
 3. форма окна = калибровочная группа: окно B⁴ × B⁶ (два шара) сохраняется только блочными поворотами O(4) × O(6) (Пати — Салам), окно B¹⁰ (один шар) — всеми O(10) (SO(10));
    проверка — доля точек окна, остающихся в окне после случайного поворота, смешивающего R⁴ и R⁶;
 4. чего идея не даёт: почему второе пространство 6-мерно; у кристаллов Z[θ]⁴ все сопряжения — двойники Лоренца (§32), так что R⁶ — не из той же арифметики, а новая структура."""
import itertools, math, numpy as np
from fractions import Fraction as F

def clifford(n):
    sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.array([[1, 0], [0, -1]], complex); I = np.eye(2); G = []
    def kron(*a):
        out = np.array([[1]], complex)
        for x in a: out = np.kron(out, x)
        return out
    m = n // 2
    for k in range(m):
        for s in (sx, sy): G.append(kron(*([sz] * k + [s] + [I] * (m - k - 1))))
    return G

if __name__ == '__main__':
    # 1. SO(6): 3 бита, чётные наборы
    ev = [b for b in itertools.product((0, 1), repeat=3) if sum(b) % 2 == 0]
    BL = lambda b: F(-1) + F(4, 3) * F(sum(b), 2) * 1                       # B − L: лептон (0 «да») −1; кварк (2 «да» = один цвет «нет») +1/3
    sec = {}
    for b in ev: sec.setdefault(sum(b), []).append(b)
    print('1. киральный спинор SO(6) (3 бита, чётные наборы): %d состояний = %s; B − L: %s → 4 = 1 + 3 (лептон + три цвета) — SU(4) Пати — Салама'
          % (len(ev), ' + '.join(str(len(v)) for k, v in sorted(sec.items())), ', '.join('%d «да»: %s' % (k, BL(v[0])) for k, v in sorted(sec.items()))), flush=True)
    # 2. Cl(10) = Cl(4) ⊗ Cl(6): киральная половина 16 по Spin(4) × Spin(6)
    g = clifford(10); I32 = np.eye(32)
    def unit(M): l = np.linalg.eigvals(M @ M)[0]; return M / np.sqrt(l)
    G10 = unit(np.linalg.multi_dot(g)); g4 = unit(g[0] @ g[1] @ g[2] @ g[3]); g6 = unit(np.linalg.multi_dot(g[4:]))
    s = '+' if np.abs(G10 - g4 @ g6).max() < 1e-9 else ('−' if np.abs(G10 + g4 @ g6).max() < 1e-9 else '?')
    P = (I32 + G10) / 2; w, V = np.linalg.eigh((P + P.conj().T) / 2); S = V[:, w > 0.5]
    M = S.conj().T @ (g4 + 2 * g6) @ S; vals = np.round(np.linalg.eigvals(M).real, 6); cnt = {}
    for v in vals: cnt[v] = cnt.get(v, 0) + 1
    lab = {3.0: '(+, +)', -3.0: '(−, −)', 1.0: '(−, +)', -1.0: '(+, −)'}
    print('2. R⁴ ⊕ R⁶ = R¹⁰: Γ₁₀ = %s γ₄·γ₆; в киральной половине (%d состояний) пары (ручность R⁴, ручность R⁶): %s → 16 = (2, 1; 4) ⊕ (1, 2; 4̄): левые дублеты — в 4, правые — в 4̄ '
          '(одно поколение Пати — Салама)' % (s, S.shape[1], ', '.join('%s: %d' % (lab.get(k, k), c) for k, c in sorted(cnt.items(), reverse=True))), flush=True)
    # 3. форма окна
    rs = np.random.default_rng(1)
    def ball(n, N): x = rs.normal(size=(N, n)); x /= np.linalg.norm(x, axis=1)[:, None]; return x * rs.uniform(0, 1, (N, 1)) ** (1 / n)
    N = 200000; prod = np.hstack([ball(4, N), ball(6, N)]); one = ball(10, N)
    Q, _ = np.linalg.qr(rs.normal(size=(10, 10)))                                  # случайный поворот R¹⁰ (смешивает R⁴ и R⁶)
    Qb = np.zeros((10, 10)); Qb[:4, :4] = np.linalg.qr(rs.normal(size=(4, 4)))[0]; Qb[4:, 4:] = np.linalg.qr(rs.normal(size=(6, 6)))[0]
    inprod = lambda X: (np.linalg.norm(X[:, :4], axis=1) <= 1 + 1e-12) & (np.linalg.norm(X[:, 4:], axis=1) <= 1 + 1e-12)
    inone = lambda X: np.linalg.norm(X, axis=1) <= 1 + 1e-12
    print('3. форма окна = калибровочная группа: окно B⁴ × B⁶ после блочного поворота O(4) × O(6) — в окне %.4f, после смешивающего поворота O(10) — %.4f; окно B¹⁰ после смешивающего — %.4f → '
          'два шара — Пати — Салам SU(4) × SU(2) × SU(2), один шар — SO(10)' % (inprod(prod @ Qb.T).mean(), inprod(prod @ Q.T).mean(), inone(one @ Q.T).mean()), flush=True)
    print('4. чего идея не даёт: почему второе пространство 6-мерно (3 бита) и откуда оно — у кристаллов Z[θ]⁴ все сопряжения Галуа — двойники Лоренца (§32), так что R⁶ — новая '
          'структура при каждом событии (слой расслоения), а не следствие той же арифметики', flush=True)
