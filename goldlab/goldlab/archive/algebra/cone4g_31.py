"""Д2к: калибровочное поле на конусе — откуда контактный член (журнал `track31-doc` §128).
Свободное U(1)-поле в калибровке Фейнмана на решётке «сечение × две плоские оси»: F = ½ ln det Δ₁⁽⁴ᴰ⁾ − ln det Δ₀⁽⁴ᴰ⁾ (духи). Компоненты A_z, A_τ — скаляры на узлах сечения — сокращаются
с духами; остаётся ½ ln det(Δ₁⁽²ᴰ⁾ + p̂²) по 1-формам сечения. Разложение Ходжа: спектр Δ₁ = спектр Δ₀ на узлах ∪ спектр Δ₂ на гранях = скаляр на исходной решётке (вершина конуса —
в центре клетки, без контактного члена) + скаляр на двойственной (вершина конуса — центр центральной грани, k-угольник площади k/4: двойственный узел в вершине — контактный член).
1/G_калибр = 1/G(скаляр, вершина вне узла) + 1/G(скаляр, вершина в узле); сравнение — с «двумя скалярами» 8s = 0.194 из запутанности (§92, без члена Кабата)."""
import os, sys, math, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cone31 import points, geometry
from cone4_31 import spectrum
if __name__ == '__main__':
    T0 = time.time(); m = float(os.environ.get('MASS', '0.1')); Np = int(os.environ.get('NP', '48'))
    p = 2 * np.pi * (np.arange(Np) + 0.5) / Np; lam = ((4 * np.sin(p / 2) ** 2)[:, None] + (4 * np.sin(p / 2) ** 2)[None, :]).ravel()
    F = lambda mu: 0.5 * np.mean(np.log(mu[:, None] + lam[None, :] + m * m).sum(0))
    for R in [float(x) for x in os.environ.get('RS', '8,12,16').split(',')]:
        out = {}
        for kind in ('square_c', 'square'):
            P = points(kind, R + 3); W, A = geometry(P); inner = np.hypot(P[:, 0], P[:, 1]) <= R
            F4 = F(spectrum(P, W, A, inner, 4)); d3 = F(spectrum(P, W, A, inner, 3)) - 0.75 * F4; d5 = F(spectrum(P, W, A, inner, 5)) - 1.25 * F4
            out[kind] = 8 * math.pi * (-(d3 - d5) / math.pi)
        g = out['square_c'] + out['square']
        print('Д2к. R = %g: 1/G — исходная решётка (вершина вне узла) %.4f, двойственная (узел в вершине) %+.4f ⇒ калибровочное поле %+.4f; «два скаляра» по запутанности 8s = 0.194 ⇒ отношение %+.2f   %.0f с'
              % (R, out['square_c'], out['square'], g, g / 0.1936, time.time() - T0), flush=True)
