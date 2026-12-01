"""Опыт по теневой части кристалла E_perp (сопряжение Галуа τ -> -1/τ, сжатие осей skewness и LLL)."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from goldlab.quantum.crystal_factor import _PRIMES_CACHE, is_prime


def next_prime(n: int) -> int:
    n = n + 1 if (n & 1) == 0 else n
    while not is_prime(n):
        n += 2
    return n


def _poly_eval(coeffs: List[int], x: int) -> int:
    v = 0
    for c in coeffs:
        v = v * x + c
    return v


def _poly_homog(coeffs: List[int], a: int, b: int) -> int:
    d = len(coeffs) - 1
    res, bp = 0, 1
    for idx in range(d, -1, -1):
        res += coeffs[idx] * (a ** (d - idx)) * bp
        bp *= b
    return res


def _lll_2d_reduce(v1: List[int], v2: List[int]) -> Tuple[List[int], List[int]]:
    """Точная 2D-редукция Гаусса–Лагранжа (теневое сжатие базиса)."""
    while True:
        n1 = sum(x * x for x in v1)
        n2 = sum(x * x for x in v2)
        if n2 < n1:
            v1, v2 = v2, v1
            n1, n2 = n2, n1
        if n1 == 0:
            break
        dot = sum(a * b for a, b in zip(v1, v2))
        mu = round(dot / n1)
        if mu == 0:
            break
        v2 = [b - mu * a for a, b in zip(v1, v2)]
    return v1, v2


def exp_shadow_poly(N: int, deg: int = 3) -> None:
    lo, hi = 1, 1 << (N.bit_length() // deg + 2)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if mid ** deg <= N:
            lo = mid
        else:
            hi = mid - 1
    m = lo
    coeffs, rem = [], N
    for _ in range(deg + 1):
        coeffs.append(rem % m)
        rem //= m
    coeffs.reverse()

    # Теневое центрирование слоёв (перенос знаков между разрядами): c_k ∈ [-m/2, m/2]
    bal = list(coeffs)
    for idx in range(deg, 0, -1):
        if bal[idx] > m // 2:
            bal[idx] -= m
            bal[idx - 1] += 1
    assert _poly_eval(bal, m) == N

    rfb = [p for p in _PRIMES_CACHE if p <= 600]
    afb_raw = sorted(set(p for p in rfb if any(_poly_eval(coeffs, r) % p == 0 for r in range(p))))
    afb_bal = sorted(set(p for p in rfb if any(_poly_eval(bal, r) % p == 0 for r in range(p))))

    def is_sm(val: int, pl: List[int]) -> bool:
        x = abs(val)
        if x == 0:
            return False
        for p in pl:
            while x % p == 0:
                x //= p
            if x == 1:
                return True
        return x == 1

    def scan(c_poly: List[int], a_max: int, b_max: int, afb_p: List[int]) -> Tuple[int, float]:
        hits, logs = 0, []
        for b in range(1, b_max + 1):
            for a in range(-a_max, a_max + 1):
                if a == 0 or math.gcd(abs(a), b) != 1:
                    continue
                rn = abs(a + b * m)
                an = abs(_poly_homog(c_poly, -a, b))
                if b <= 3 and abs(a) <= 20:
                    logs.append(an.bit_length() * math.log10(2.0))
                if is_sm(rn, rfb) and is_sm(an, afb_p):
                    hits += 1
        return hits, float(np.mean(logs)) if logs else 0.0

    # Одинаковая площадь просеивания (~30 000 пар): без тени (квадрат) vs С ТЕНЬЮ (сжатие осей skewness)
    s_opt = max(1.0, (max(1, abs(bal[-1])) / max(1, abs(bal[0]))) ** (1.0 / deg))
    area = 150 * 100
    a_sh = int(min(1500, max(50, round(math.sqrt(area * s_opt)))))
    b_sh = max(5, int(round(area / a_sh)))

    hits_raw, log_raw = scan(coeffs, 150, 100, afb_raw)
    hits_bal, log_bal = scan(bal, a_sh, b_sh, afb_bal)

    # Теневая LLL-проекция (сопряжённый вектор в 2D-решётке x + y·m ≡ 0 mod N)
    v1, _ = _lll_2d_reduce([N, 0], [m, 1])
    norm2 = v1[0] * v1[0] + v1[1] * v1[1]
    log_lll = 0.5 * norm2.bit_length() * math.log10(2.0)
    log_sq = 0.5 * N.bit_length() * math.log10(2.0)

    print(f"  [d={deg}, N ~ 10^{len(str(N))-1} ({N.bit_length()} бит)]")
    print(f"    Без тени (base-m, 150×100)              : <log10|norm_alg|> = {log_raw:5.2f} | 2-стор. гладких = {hits_raw}")
    print(f"    С ТЕНЬЮ (центрир. + skew s={s_opt:5.1f}, {a_sh:4d}×{b_sh:3d}): <log10|norm_alg|> = {log_bal:5.2f} | 2-стор. гладких = {hits_bal}")
    print(f"    Теневая LLL-проекция 2D-решётки         : log10‖v_min‖ = {log_lll:5.2f} vs √N = {log_sq:5.2f} (сдвиг {log_sq - log_lll:+.2f} пор.)")


def main() -> int:
    print("=" * 108)
    print("  ОПЫТ ПО ТЕНЕВОЙ ЧАСТИ КРИСТАЛЛА E_perp (ГАЛУА-СОПРЯЖЕНИЕ + СЖАТИЕ ОСЕЙ SKEWNESS + LLL)")
    print("=" * 108)
    pi_s = "31415926535897932384626433832795028841971693993751"
    e_s = "27182818284590452353602874713526624977572470936999"
    for half_d in (8, 12, 20, 50):
        N = next_prime(int(pi_s[:half_d])) * next_prime(int(e_s[:half_d]))
        exp_shadow_poly(N, deg=3 if half_d <= 20 else 4)
    print("=" * 108)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
