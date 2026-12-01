"""Бенчмарк единой 3-слойной системы `CrystalFactorEngine` (30–50+ цифр + 333-битные 10¹⁰⁰ резонансы)."""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from goldlab.quantum.crystal_factor import _PRIMES_CACHE, crystal_factor, is_prime


def next_prime(n: int) -> int:
    n = n + 1 if (n & 1) == 0 else n
    while not is_prime(n):
        n += 2
    return n


def make_smooth_prime_near(bits: int, B: int = 2500) -> int:
    rng = np.random.default_rng(777)
    small = [p for p in _PRIMES_CACHE if 3 <= p <= B]
    for _ in range(5000):
        m = 2
        while m.bit_length() < bits - 1:
            m *= int(rng.choice(small))
        if m.bit_length() > bits + 2:
            continue
        if is_prime(m + 1):
            return m + 1
        if is_prime(m - 1):
            return m - 1
    raise RuntimeError("smooth prime not found")


def main() -> int:
    # Прогрев Numba JIT на маленьком числе (MPQS + SIQS-12T)
    crystal_factor(next_prime(10**11 + 17) * next_prime(271828182845))
    crystal_factor(next_prime(10**14 + 17) * next_prime(271828182845909))

    p_close = next_prime(10 ** 50 + 13)
    q_close = next_prime(10 ** 50 + 4001)
    p_sm = make_smooth_prime_near(166, B=2500)
    q_rand = next_prime(3 * (10 ** 49) + 17)

    # Жёсткие СЛУЧАЙНЫЕ далёкие полупростые (p/q ≈ π/e ≈ 1.1557 — Слой 1 и Слой 2 НЕ помогут!)
    pi_str = "31415926535897932384626433832795028841971693993751"
    e_str = "27182818284590452353602874713526624977572470936999"

    def hard_pair(half_digits: int) -> int:
        p = next_prime(int(pi_str[:half_digits]))
        q = next_prime(int(e_str[:half_digits]))
        return p * q

    cases = [
        ("100-знач. (333 бит, близкие p≈q)", p_close * q_close, 10.0),
        ("100-знач. (330 бит, p±1 гладкое)", p_sm * q_rand, 10.0),
        ("30-знач.  (100 бит, ЖЁСТКИЙ π×e)", hard_pair(15), 20.0),
        ("36-знач.  (119 бит, ЖЁСТКИЙ π×e)", hard_pair(18), 30.0),
        ("40-знач.  (133 бит, ЖЁСТКИЙ π×e)", hard_pair(20), 40.0),
        ("44-знач.  (146 бит, ЖЁСТКИЙ π×e)", hard_pair(22), 50.0),
        ("48-знач.  (159 бит, ЖЁСТКИЙ π×e)", hard_pair(24), 60.0),
        ("50-знач.  (166 бит, ЖЁСТКИЙ π×e)", hard_pair(25), 60.0),
        ("54-знач.  (179 бит, ЖЁСТКИЙ π×e)", hard_pair(27), 90.0),
        ("58-знач.  (193 бит, ЖЁСТКИЙ π×e)", hard_pair(29), 120.0),
    ]

    print("=" * 116)
    print("  ЕДИНЫЙ 3-СЛОЙНЫЙ ДВИЖОК `CrystalFactorEngine v2` (Конус + Буст/ECM + 12-ядерный SIQS Gray + 1-LP)")
    print("=" * 116)
    for label, N, tout in cases:
        g, info, dt = crystal_factor(N, timeout_s=tout)
        ok = (g is not None and 1 < g < N and N % g == 0)
        mark = "OK  " if ok else "WALL"
        g_str = f"{str(g)[:12]}..." if (ok and len(str(g)) > 16) else (str(g) if ok else "-")
        print(f"  [{mark}] {label:34s} | {dt:6.3f}s | p={g_str:16s} | {info}")
    print("=" * 116)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
