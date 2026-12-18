"""
Galois Shadow Streaming — «неубиваемая» передача сигналов и изображений
напрямую из аксиомы золотого кристалла Z[τ] (|Δx| · |Δx'| ≥ 1, GoldenRing.lean).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy.interpolate import NearestNDInterpolator, griddata
from scipy.spatial import cKDTree

TAU = (1.0 + 5.0 ** 0.5) / 2.0
TAU_P = -1.0 / TAU
SQRT5 = 5.0 ** 0.5


def galois_shadow_1d(n: int) -> np.ndarray:
    """Точные теневые координаты c' = a + b·τ' для первых n точек 1D золотого кристалла."""
    r = 1.0
    length = n * SQRT5 / (2.0 * r) * 1.12 + 4.0
    cs, cps = [], []
    b_lo = math.floor(-r / SQRT5) - 2
    b_hi = math.ceil((length + r) / SQRT5) + 3
    for b in range(b_lo, b_hi):
        alo = max(math.ceil(-b * TAU), math.ceil(-r - b * TAU_P))
        ahi = min(math.floor(length - b * TAU), math.floor(r - b * TAU_P))
        if ahi < alo:
            continue
        a = np.arange(alo, ahi + 1, dtype=np.float64)
        cs.append(a + b * TAU)
        cps.append(a + b * TAU_P)
    c = np.concatenate(cs)
    cp = np.concatenate(cps)
    idx = np.argsort(c)[:n]
    return cp[idx]


def galois_order_1d(n: int) -> np.ndarray:
    """Порядок передачи 1D-индексов, отсортированный по Галуа-тени c'."""
    return np.argsort(galois_shadow_1d(n))


def galois_orders_2d(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
    """Два 2D-порядка передачи пикселей в теневом пространстве Z[τ]²:
      1) `ord_radius`: строго по правилу окна |shadow| ≤ r (растущий шар тени);
      2) `ord_morton`: Z-кривая Мортона в 2D-пространстве теней (sx, sy) —
         любой произвольный отрезок потока образует равномерную Delone-сетку по кадру.
    """
    sy = galois_shadow_1d(h)
    sx = galois_shadow_1d(w)
    SY, SX = np.meshgrid(sy, sx, indexing="ij")
    ord_radius = np.argsort((SX * SX + SY * SY).ravel())

    ix = np.floor((SX.ravel() - SX.min()) / (SX.max() - SX.min() + 1e-12) * 1023.999).astype(np.uint32)
    iy = np.floor((SY.ravel() - SY.min()) / (SY.max() - SY.min() + 1e-12) * 1023.999).astype(np.uint32)
    morton = np.zeros_like(ix)
    for bit in range(10):
        morton |= ((ix >> bit) & 1) << (2 * bit)
        morton |= ((iy >> bit) & 1) << (2 * bit + 1)
    ord_morton = np.argsort(morton, kind="stable")
    return ord_radius, ord_morton


def make_test_image(h: int = 128, w: int = 128) -> np.ndarray:
    """Тестовая RGB-сцена: планета с кольцом, луна, градиент и волновой узор."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64) / float(h)
    r_main = np.sqrt((xx - 0.50) ** 2 + (yy - 0.48) ** 2)
    r_moon = np.sqrt((xx - 0.24) ** 2 + (yy - 0.26) ** 2)

    dx, dy = xx - 0.50, yy - 0.48
    u = dx * 0.90 + dy * 0.44
    v = -dx * 0.44 + dy * 0.90
    r_ring = np.sqrt((u / 0.38) ** 2 + (v / 0.13) ** 2)
    ring = np.exp(-((r_ring - 1.0) / 0.11) ** 2)

    planet = 1.0 / (1.0 + np.exp((r_main - 0.20) / 0.008))
    shade = np.clip(0.35 + 0.85 * ((xx - 0.38) * 1.9 - (yy - 0.55) * 1.2), 0.12, 1.15)
    bands = 0.5 + 0.5 * np.sin(2.0 * math.pi * (yy * 14.0 + 0.25 * np.sin(2.0 * math.pi * xx * 3.0)))
    moon = 1.0 / (1.0 + np.exp((r_moon - 0.085) / 0.006))

    bg_r = 0.06 + 0.14 * np.exp(-((xx - 0.78) ** 2 + (yy - 0.22) ** 2) / 0.09)
    bg_g = 0.09 + 0.16 * np.exp(-((xx - 0.25) ** 2 + (yy - 0.78) ** 2) / 0.11)
    bg_b = 0.18 + 0.22 * (1.0 - yy) + 0.08 * np.sin(2.0 * math.pi * xx * 6.0) * np.cos(2.0 * math.pi * yy * 6.0)

    R = bg_r * (1 - planet) + planet * shade * (0.78 + 0.20 * bands)
    G = bg_g * (1 - planet) + planet * shade * (0.44 + 0.28 * bands)
    B = bg_b * (1 - planet) + planet * shade * (0.28 + 0.18 * (1 - bands))

    ring_vis = ring * np.where(v > 0, 1.0, 1.0 - planet)
    R = np.clip(R + ring_vis * 0.78, 0, 1)
    G = np.clip(G + ring_vis * 0.64, 0, 1)
    B = np.clip(B + ring_vis * 0.40, 0, 1)

    R = R * (1 - moon) + moon * 0.55
    G = G * (1 - moon) + moon * 0.85
    B = B * (1 - moon) + moon * 0.98
    return np.clip(np.stack([R, G, B], axis=-1), 0.0, 1.0)


def reconstruct_2d(img: np.ndarray, order: np.ndarray, keep_tx_mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Восстановление RGB-картинки по принятым пикселям обычной линейной интерполяцией (0 нейросетей!)."""
    h, w, ch = img.shape
    n = h * w
    keep_phys = np.zeros(n, dtype=bool)
    keep_phys[order[keep_tx_mask]] = True

    yy, xx = np.mgrid[0:h, 0:w]
    pts_all = np.column_stack([yy.ravel(), xx.ravel()]).astype(np.float64)
    pts_k = pts_all[keep_phys]

    d_nn, _ = cKDTree(pts_k).query(pts_all, k=1)
    max_hole_r = float(d_nn.max())

    rec = np.empty((n, ch), dtype=np.float64)
    flat = img.reshape(n, ch)
    nn_interp = NearestNDInterpolator(pts_k, flat[keep_phys])
    for c_i in range(ch):
        v = griddata(pts_k, flat[keep_phys, c_i], pts_all, method="linear")
        nan = np.isnan(v)
        if nan.any():
            v[nan] = nn_interp(pts_all[nan])[:, c_i]
        rec[:, c_i] = np.clip(v, 0.0, 1.0)

    rec_img = rec.reshape(h, w, ch)
    rmse = float(np.sqrt(np.mean((rec_img - img) ** 2)))
    psnr = 20.0 * math.log10(1.0 / max(rmse, 1e-12))
    return rec_img, max_hole_r, psnr


def bench_1d() -> None:
    n = 2048
    t = np.linspace(0.0, 1.0, n)
    sig = np.sin(2 * math.pi * 5 * t) + 0.6 * np.cos(2 * math.pi * 13 * t + 0.4) + 0.3 * np.sin(2 * math.pi * 29 * t)
    rng = np.random.default_rng(42)
    perms = {
        "Raw": np.arange(n),
        "Block 32x64": np.arange(n).reshape(32, 64).T.ravel(),
        "Random": rng.permutation(n),
        "Galois Z[tau]": galois_order_1d(n),
    }
    scenarios = [
        ("50% сплошной обрыв", np.isin(np.arange(n), np.arange(400, 400 + int(0.50 * n)))),
        ("75% сплошной обрыв", np.isin(np.arange(n), np.arange(200, 200 + int(0.75 * n)))),
        ("90% сплошной обрыв", np.isin(np.arange(n), np.arange(100, 100 + int(0.90 * n)))),
        ("Глушилка period=32 (50%)", (np.arange(n) % 32) < 16),
    ]
    print("=== 1D СИГНАЛ (N = 2048, 0% избыточности, 0 байт на таблицу) ===")
    for sname, lost_tx in scenarios:
        print(f"\n-- {sname} --")
        for mname, p in perms.items():
            lost_phys = np.zeros(n, dtype=bool)
            lost_phys[p[lost_tx]] = True
            d = np.diff(np.concatenate(([0], lost_phys.astype(int), [0])))
            st, en = np.where(d == 1)[0], np.where(d == -1)[0]
            max_h = int((en - st).max()) if len(st) else 0
            keep = ~lost_phys
            rec = np.interp(np.arange(n), np.where(keep)[0], sig[keep])
            rmse = float(np.sqrt(np.mean((rec - sig) ** 2)))
            psnr = 20.0 * math.log10((sig.max() - sig.min()) / max(rmse, 1e-12))
            print(f"  {mname:15s}: max_hole={max_h:4d}  PSNR={psnr:6.2f} dB")


def bench_2d(save_png: bool = True) -> None:
    h, w = 128, 128
    n = h * w
    img = make_test_image(h, w)
    ord_rad, ord_morton = galois_orders_2d(h, w)
    rng = np.random.default_rng(42)
    yy_i, xx_i = np.mgrid[0:h, 0:w]
    orders = {
        "Raw": np.arange(n),
        "Block 8x8": np.argsort(((yy_i % 8) * 8 + (xx_i % 8)).ravel(), kind="stable"),
        "Random": rng.permutation(n),
        "Galois |s|<=r": ord_rad,
        "Galois Z[tau]^2": ord_morton,
    }
    scenarios = [
        ("Первые 8% потока (92% оборвалось!)", np.arange(n) < int(0.08 * n)),
        ("Случайный 12% кусок из середины (44%..56%)", (np.arange(n) >= int(0.44 * n)) & (np.arange(n) < int(0.56 * n))),
        ("80% сплошной blackout в середине (20% выжило)", (np.arange(n) < int(0.10 * n)) | (np.arange(n) >= int(0.90 * n))),
    ]
    print("\n=== 2D ИЗОБРАЖЕНИЕ RGB (128x128, 0% избыточности, 0 нейросетей) ===")
    saved = {}
    for sname, keep_mask in scenarios:
        print(f"\n-- {sname} --")
        for mname, o in orders.items():
            rec, mr, psnr = reconstruct_2d(img, o, keep_mask)
            print(f"  {mname:16s}: max_hole_r={mr:5.2f} px  PSNR={psnr:6.2f} dB")
            if sname.startswith("Первые 8%") and mname in ("Raw", "Block 8x8", "Random", "Galois |s|<=r"):
                saved[("prog8", mname)] = (rec, mr, psnr)
            if sname.startswith("Случайный 12%") and mname in ("Raw", "Block 8x8", "Random", "Galois Z[tau]^2"):
                saved[("mid12", mname)] = (rec, mr, psnr)

    if save_png:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 5, figsize=(16, 6.8), facecolor="#0b0f14")
        fig.suptitle(
            "Galois Shadow Streaming (|dx|*|dx'| >= 1): 0% overhead, 0 tables, pure linear interpolation",
            color="#e6edf3", fontsize=13, fontweight="bold", y=0.98,
        )
        rows_cfg = [
            (0, "First 8% only\n(92% cut off!)", "prog8", ("Raw", "Block 8x8", "Random", "Galois |s|<=r")),
            (1, "12% slice from\nstream middle", "mid12", ("Raw", "Block 8x8", "Random", "Galois Z[tau]^2")),
        ]
        for r_i, ylabel, tag, keys in rows_cfg:
            items = [("Original\n(100%)", img, 0.0, float("inf"))] + [(k, *saved[(tag, k)]) for k in keys]
            for ax, (title, im, mr, psnr) in zip(axes[r_i], items):
                ax.imshow(im)
                ax.set_xticks([]); ax.set_yticks([])
                is_g = "Galois" in title
                for sp in ax.spines.values():
                    sp.set_edgecolor("#f59e0b" if is_g else "#1e2a3a")
                    sp.set_linewidth(2.2 if is_g else 1.0)
                sub = "Reference" if math.isinf(psnr) else f"max hole {mr:.2f} px\nPSNR {psnr:.2f} dB"
                ax.set_title(f"{title}\n{sub}", color="#f59e0b" if is_g else "#c9d1d9", fontsize=9.5)
            axes[r_i, 0].set_ylabel(ylabel, color="#8b949e", fontsize=10)

        out_dir = Path(__file__).resolve().parent / "out"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_png = out_dir / "galois_stream_demo.png"
        plt.tight_layout(rect=[0, 0, 1, 0.94])
        plt.savefig(out_png, dpi=150, facecolor=fig.get_facecolor())
        plt.close(fig)
        print(f"\nSaved visual comparison -> {out_png}")


if __name__ == "__main__":
    bench_1d()
    bench_2d(save_png=True)
