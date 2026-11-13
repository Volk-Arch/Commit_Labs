"""Масса = как часто цепочка поворачивает (журнал `track31-doc` §260; мысль пользователя: «безмассовая летит со светом, чем больше масса, тем меньше скорость»).
Самая простая машина — «шахматная доска» Фейнмана как дискретная квантовая прогулка в 1+1: на каждом шаге правый и левый бегуны по свету; в событии j цепочка может повернуть
с амплитудой sin θ_j (монета [[cos θ, −i sin θ], [−i sin θ, cos θ]]), затем сдвиг R → j+1, L → j−1. При θ = 0 — свет (E = ±k); при постоянном θ: cos E = cos θ · cos k ⇒ масса = θ.
Здесь повороты разрешены только на подмножестве событий плотности p: (а) «глубокие» — {jτ} < p (окно тени, гипероднородно; вложенные окна p_k = p₀τ^{−k}); (б) случайные той же плотности.
Масса — щель квазиэнергий у нуля (кольцо L); скорость — групповая, из движения волнового пакета с импульсом k₀. Проверки: m ≈ θ·p (линейно по частоте поворотов);
вложенные окна дают лестницу ×τ; структура против случайности (как dirac-doc §50); тяжелее ⇒ медленнее: v_g = cos θ_eff sin k / sin E."""
import os, sys, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
from goldlab.physics.coinwalk import walk_op, gap, vgroup
TAU = (1 + 5 ** 0.5) / 2; T0 = time.time()
L = 1000; j = np.arange(L); frac = (j * TAU) % 1.0; rng = np.random.default_rng(1)
th = 0.3
print('кольцо L = %d, угол поворота θ = %.2f; масса = щель квазиэнергий у нуля' % (L, th))
print('постоянный поворот везде: щель %.4f (теория θ = %.4f)' % (gap(np.full(L, th)), th), flush=True)
print('плотность p | глубокие {jτ} < p: щель, щель/(θp) | случайные: щель, щель/(θp)')
for p in (0.5, 0.3, 0.2, 0.1, 0.05):
    t_deep = np.where(frac < p, th, 0.0); t_rand = np.where(rng.random(L) < p, th, 0.0)
    gd, gr = gap(t_deep), gap(t_rand)
    print('   %.2f | %.4f  %.3f | %.4f  %.3f   %.0f с' % (p, gd, gd / (th * p), gr, gr / (th * p), time.time() - T0), flush=True)
print('вложенные окна p_k = 0.5·τ^{−k}: щели и отношения соседних (ожидание τ = 1.618 при линейности):')
gs = []
for k in range(5):
    p = 0.5 * TAU ** (-k); gs.append(gap(np.where(frac < p, th, 0.0)))
print('   ' + ' '.join('%.4f' % g for g in gs) + ';  отношения ' + ' '.join('%.3f' % (gs[i] / gs[i + 1]) for i in range(4)), flush=True)
print('тяжелее ⇒ медленнее: закон дисперсии по спектральной функции (пики E(k) по плоским волнам), подгонка E² = m² + v²k²:')
for p in (0.5, 0.2):
    tt = np.where(frac < p, th, 0.0); w, V = np.linalg.eig(walk_op(tt).toarray()); E = -np.angle(w); out = []
    for n_ in (1, 2, 3, 5, 8, 12, 16, 24):
        k = 2 * np.pi * n_ / L; ph = np.exp(-1j * k * j); A = np.abs(ph @ V[:L]) ** 2 + np.abs(ph @ V[L:]) ** 2; q = np.argmax(np.where(E > 0, A, 0)); out.append((k, E[q]))
    ks, Es = np.array(out).T; c2 = np.polyfit(ks ** 2, Es ** 2, 1); v = np.sqrt(c2[0]); m = np.sqrt(max(c2[1], 0))
    print('   p = %.1f: m = %.4f (θp = %.4f), v = %.3f; групповая скорость v²k/E при k = %.3f: %.3f' % (p, m, th * p, v, ks[4], v * v * ks[4] / Es[4]), flush=True)
print('прогулка уголками: готово   %.0f с' % (time.time() - T0))
