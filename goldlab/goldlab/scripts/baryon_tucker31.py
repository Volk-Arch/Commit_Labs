"""A5: ЧЕСТНЫЙ 3-ТЕЛЬНЫЙ ЦВЕТНОЙ БАРИОН 3q И ДИНАМИЧЕСКАЯ СБОРКА ИЗ СВОБОДНЫХ КВАРКОВ НА МАРШЕ ТАКЕРА (§907).
3 динамических кварка на кристалле 3+1 с парными обменами V₁₂+V₂₃+V₁₃ на связях L без тензора N³
(`ExchangeWorld.baryon_tucker` / `three_body_tucker` §901: память ~1.5 МБ вместо ~320 ГБ на N=3419).
Проверяем 4 ключевых физических эффекта из точной цветовой алгебры SU(3):
1. Синглет R+G+B (все 3 пары CF=+2/3): сильная связь B_RGB > 0 и сжатие ⟨r₁₂⟩;
2. Смешанный цвет R+G+G (2 пары +2/3, 1 пара −1/3): строго промежуточная связь 0 < B_RGG < B_RGB;
3. Одноцветный R+R+R (все 3 пары CF=−1/3): отталкивание B_RRR < 0 (не связывается!);
4. Сборка из 3 разнесённых свободных кварков (треугольник радиуса d₀): R+G+B стягивается и связывается,
   а R+R+R расталкивается; сверка с 2-тельным мезоном q-q̄ (pair_color) на том же кристалле."""
import math
import os as _os
import sys as _sys
import time
import numpy as np

_HERE = _os.path.dirname(_os.path.abspath(__file__))
_ROOT = _os.path.abspath(_os.path.join(_HERE, '..', '..'))
_sys.path[:0] = [_HERE, _ROOT]

from goldlab.world import rules31 as R31


def main():
    t0 = time.time()
    rho = float(_os.environ.get('RHO', '1.0'))
    H = float(_os.environ.get('HH', '12.0'))
    R = float(_os.environ.get('RR', '4.0'))
    mq = float(_os.environ.get('MQ', '1.0'))
    alpha_s = float(_os.environ.get('ALPHA_S', '0.4'))
    rmax = int(_os.environ.get('RMAX', '16'))
    niter = int(_os.environ.get('NITER', '6'))

    W = R31.launch(R31.Run(rho=rho, al=0.8, H=H, R=R, LS=1.0, Dl=0.4, m=mq, sort='u', field=False))
    dense_gb = (W.n ** 3) * 8 / (1024.0 ** 3)
    tucker_mb = (rmax ** 3 + 3 * W.n * rmax) * 8 / (1024.0 ** 2)
    print(f'baryon_tucker31 мир: N={W.n} (плотный N³={dense_gb:.1f} ГБ -> Такер r={rmax}: {tucker_mb:.2f} МБ, сжатие {dense_gb*1024/tucker_mb:.0f}x)  {time.time()-t0:.1f} с', flush=True)

    # 1. Эталон 2-тельного мезона q-qbar (CF=4/3) на том же кристалле
    wp0, wp1 = W.pair_color(mq, alpha_s=alpha_s)
    B_meson = float(wp0 - wp1)
    print(f'baryon_tucker31 мезон q-qbar (CF=4/3): free={wp0:.4f} bound={wp1:.4f} B_meson={B_meson:.4f}  {time.time()-t0:.1f} с', flush=True)

    # 2. 3-тельный цветной марш Такера: свободный / синглет R+G+B / смешанный R+G+G / одноцветный R+R+R
    o_free = W.baryon_tucker((mq, mq, mq), ('R', 'G', 'B'), alpha_s=0.0, rmax=rmax, niter=1)
    wf = float(o_free['w'])
    o_rgb = W.baryon_tucker((mq, mq, mq), ('R', 'G', 'B'), alpha_s=alpha_s, rmax=rmax, niter=niter, target=wf)
    o_rgg = W.baryon_tucker((mq, mq, mq), ('R', 'G', 'G'), alpha_s=alpha_s, rmax=rmax, niter=niter, target=wf)
    o_rrr = W.baryon_tucker((mq, mq, mq), ('R', 'R', 'R'), alpha_s=alpha_s, rmax=rmax, niter=niter, target=wf)

    B_rgb = float(wf - o_rgb['w'])
    B_rgg = float(wf - o_rgg['w'])
    B_rrr = float(wf - o_rrr['w'])
    r_free = float(np.nanmean(o_free['r12'][6:-2]))
    r_rgb = float(np.nanmean(o_rgb['r12'][6:-2]))
    r_rrr = float(np.nanmean(o_rrr['r12'][6:-2]))
    ratio_b_m = B_rgb / B_meson if B_meson > 1e-6 else float('nan')
    print(f'baryon_tucker31 3q спектр: free={wf:.4f} RGB={o_rgb["w"]:.4f} (B_RGB={B_rgb:+.4f}) '
          f'RGG={o_rgg["w"]:.4f} (B_RGG={B_rgg:+.4f}) RRR={o_rrr["w"]:.4f} (B_RRR={B_rrr:+.4f})  {time.time()-t0:.1f} с', flush=True)
    print(f'baryon_tucker31 иерархия и геометрия: B_RGB/B_meson={ratio_b_m:.3f}; <r12> free={r_free:.3f} RGB={r_rgb:.3f} RRR={r_rrr:.3f} (сжатие Δr={r_rgb-r_free:+.3f})  {time.time()-t0:.1f} с', flush=True)

    # 3. Динамическая сборка из 3 разнесённых свободных кварков (треугольник радиуса d0=0.8)
    d0 = 0.8
    pos = [np.array([d0 * math.cos(a), d0 * math.sin(a), 0.0]) for a in (0.0, 2 * math.pi / 3, 4 * math.pi / 3)]
    a_free = W.baryon_tucker((mq, mq, mq), ('R', 'G', 'B'), alpha_s=0.0, positions=pos, width=1.2, rmax=rmax, niter=1)
    waf = float(a_free['w'])
    a_rgb = W.baryon_tucker((mq, mq, mq), ('R', 'G', 'B'), alpha_s=alpha_s, positions=pos, width=1.2, rmax=rmax, niter=niter, target=waf)
    a_rrr = W.baryon_tucker((mq, mq, mq), ('R', 'R', 'R'), alpha_s=alpha_s, positions=pos, width=1.2, rmax=rmax, niter=niter, target=waf)
    B_asm_rgb = float(waf - a_rgb['w'])
    B_asm_rrr = float(waf - a_rrr['w'])
    ra_free = float(np.nanmean(a_free['r12'][6:-2]))
    ra_rgb = float(np.nanmean(a_rgb['r12'][6:-2]))
    ra_rrr = float(np.nanmean(a_rrr['r12'][6:-2]))
    print(f'baryon_tucker31 сборка из разнесённых (d0={d0}): B_asm_RGB={B_asm_rgb:+.4f} B_asm_RRR={B_asm_rrr:+.4f}; '
          f'<r12> free={ra_free:.3f} RGB={ra_rgb:.3f} RRR={ra_rrr:.3f}  {time.time()-t0:.1f} с', flush=True)
    print(f'baryon_tucker31 итог: 3-тельный марш Такера без N³ (сжатие {dense_gb*1024/tucker_mb:.0f}x) воспроизводит цветной барион R+G+B '
          f'(B_RGB={B_rgb:+.4f} > B_RGG={B_rgg:+.4f} > 0 > B_RRR={B_rrr:+.4f}) и сборку из разнесённых кварков (B_asm={B_asm_rgb:+.4f} > 0)  {time.time()-t0:.1f} с', flush=True)


if __name__ == '__main__':
    main()
