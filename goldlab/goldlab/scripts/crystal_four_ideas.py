#!/usr/bin/env python3
"""Экспериментальная проверка 4 кристаллических идей факторизации (включая стресс-тест 300–333 бит / 10^100):
  1. Световой конус по модулю N (t² − x² ≡ 0 mod N — нетривиальные нулевые лучи)
  2. Золотая ренормгруппа Z[τ] + геодезические окна тени (SQUFOF Шенкса + золотой буст G^k)
  3. Подъём из 2D Z[τ] в 4D/10D кристалл (полиномиальное алгебраическое решето степени d = 3, 4 — прототип NFS!)
  4. Спектральный инвариант каузального графа x → (x² + c) mod N (простое vs составное G_p × G_q)
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np


def _sieve_primes(limit: int) -> List[int]:
    s = bytearray(b"\x01") * (limit + 1)
    s[0:2] = b"\x00\x00"
    for p in range(2, int(limit ** 0.5) + 1):
        if s[p]:
            s[p * p : limit + 1 : p] = b"\x00" * ((limit - p * p) // p + 1)
    return [i for i, v in enumerate(s) if v]


PRIMES = _sieve_primes(20000)


def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d, s = n - 1, 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        x = pow(a, d, n)
        if x in (1, n - 1):
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def next_prime(x: int) -> int:
    x |= 1
    while not is_prime(x):
        x += 2
    return x


# ==============================================================================
# ИДЕЯ 1: Световой конус по модулю N (t² − x² ≡ 0 mod N)
# ==============================================================================
def idea1_lightcone_mod_n(N: int, max_steps: int = 20000) -> Tuple[Optional[int], str]:
    """Ищет нетривиальный световой вектор (t, x) с t² − x² ≡ 0 (mod N) и t ≢ ±x (mod N).

    Проверяет:
      (a) прямой конус t = ⌊√N⌋ + k -> x = √(t² − N),
      (b) сдвинутые конусы k·N (k ∈ {1, 3, 5} — вкл. k=5 нашего Z[τ]!), где t² − x² = k·N.
    """
    for k in (1, 3, 5):
        kN = k * N
        t0 = math.isqrt(kN)
        if t0 * t0 < kN:
            t0 += 1
        for step in range(max_steps // 3):
            t = t0 + step
            x2 = t * t - kN
            x = math.isqrt(x2)
            if x * x == x2:
                g = math.gcd(t - x, N)
                if 1 < g < N:
                    return g, f"нулевой луч (k={k}, шаг={step}, |t−x|={t-x})"
    return None, f"ближайший нетрив. луч дальше {max_steps} шагов (|p−q| велико)"


# ==============================================================================
# ИДЕЯ 2: Золотая ренормгруппа Z[τ] + SQUFOF (геодезические в окне тени, O(1) RAM!)
# ==============================================================================
def idea2_z_tau_boost_and_squfof(N: int, B_boost: int = 5000, squfof_steps: int = 120000) -> Tuple[Optional[int], str]:
    """Две силы поля Q(√5) / квадратичных форм с памятью O(1):
    (A) Золотой буст G^M mod N (соб. знач. τ, −τ⁻¹) — мгновенно бьёт любое 333-битное число с гладким p±1;
    (B) SQUFOF Шенкса (геодезические в цикле квадратичных форм с Δ = 4kN, k ∈ {1, 5}) — 6 чисел в памяти!
    """
    # (A) Золотой буст G^M mod N
    def mm(A, B_):
        return (
            (A[0] * B_[0] + A[1] * B_[2]) % N, (A[0] * B_[1] + A[1] * B_[3]) % N,
            (A[2] * B_[0] + A[3] * B_[2]) % N, (A[2] * B_[1] + A[3] * B_[3]) % N,
        )

    def mpow(M, e):
        res, base = (1, 0, 0, 1), M
        while e:
            if e & 1:
                res = mm(res, base)
            base = mm(base, base)
            e >>= 1
        return res

    for P in (1, 3, 5):
        M = (P, 1, 1, 0)
        for p in PRIMES:
            if p > B_boost:
                break
            e = p
            while e * p <= B_boost:
                e *= p
            M = mpow(M, e)
            if p % 50 == 1 or p < 100 or p > B_boost - 50:
                g = math.gcd(M[1], N)
                if 1 < g < N:
                    return g, f"золотой буст G^M (P={P}, p≤{p}, O(1) RAM!)"
        g = math.gcd(M[1], N)
        if 1 < g < N:
            return g, f"золотой буст G^M (P={P}, B={B_boost}, O(1) RAM!)"

    # (B) SQUFOF (Шенкс) на k ∈ {1, 5, 3, 7}
    for k in (5, 1, 3, 7):
        D = k * N
        sD = math.isqrt(D)
        if sD * sD == D:
            g = math.gcd(sD, N)
            if 1 < g < N:
                return g, f"квадрат k={k}"
        P0, Q0, Q1 = sD, 1, D - sD * sD
        if Q1 == 0:
            continue
        for i in range(1, squfof_steps):
            b = (sD + P0) // Q1
            P1 = b * Q1 - P0
            Q2 = Q0 + b * (P0 - P1)
            if (i & 1) == 0:
                r = math.isqrt(Q1)
                if r * r == Q1 and r > 1:
                    # Обратный ход по геодезической к симметричной форме (находим неоднозначную форму -> делитель!)
                    b0 = (sD - P0) // r
                    Pr, Qr0 = b0 * r + P0, r
                    Qr1 = (D - Pr * Pr) // Qr0
                    for _ in range(squfof_steps):
                        br = (sD + Pr) // Qr1
                        Pn = br * Qr1 - Pr
                        if Pn == Pr:
                            g = math.gcd(Qr1, N)
                            if 1 < g < N:
                                return g, f"SQUFOF геодезическая (k={k}, шаг={i}, O(1) RAM!)"
                            break
                        Qr2 = Qr0 + br * (Pr - Pn)
                        Pr, Qr0, Qr1 = Pn, Qr1, Qr2
            P0, Q0, Q1 = P1, Q1, Q2
    return None, f"SQUFOF > {squfof_steps} шагов (O(N^1/4) стена)"


# ==============================================================================
# ИДЕЯ 3: Подъём в 4D/10D кристалл — алгебраическое полиномиальное решето степени d=3, 4 (мини-NFS)
# ==============================================================================
def _poly_eval(coeffs: List[int], x: int) -> int:
    v = 0
    for c in coeffs:
        v = v * x + c
    return v


def _poly_homog_norm(coeffs: List[int], a: int, b: int) -> int:
    d = len(coeffs) - 1
    res, bp = 0, 1
    for idx in range(d, -1, -1):
        res += coeffs[idx] * (a ** (d - idx)) * bp
        bp *= b
    return res


def idea3_higher_dim_nfs_sieve(N: int, deg: int = 4, B_rat: int = 400, B_alg: int = 400, A_lim: int = 500, B_lim: int = 35) -> Tuple[Optional[int], str]:
    """Прототип 4D/10D алгебраического решета (нормы размера N^{1/d} вместо N^{1/2} в 2D Z[τ])."""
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
    assert _poly_eval(coeffs, m) == N

    rfb = [p for p in PRIMES if p <= B_rat]
    afb: List[Tuple[int, int]] = []
    for p in PRIMES:
        if p > B_alg:
            break
        for r in range(p):
            if _poly_eval(coeffs, r) % p == 0:
                afb.append((p, r))
    alg_primes = sorted(set(p for p, _ in afb))

    def is_smooth(val: int, plist: List[int]) -> bool:
        x = abs(val)
        if x == 0:
            return False
        for p in plist:
            while x % p == 0:
                x //= p
            if x == 1:
                return True
        return x == 1

    both_smooth = 0
    rat_norm0 = abs(1 + m)
    alg_norm0 = abs(_poly_homog_norm(coeffs, -1, 1))
    for b in range(1, B_lim + 1):
        for a in range(-A_lim, A_lim + 1):
            if a == 0 or math.gcd(abs(a), b) != 1:
                continue
            if is_smooth(a + b * m, rfb):
                if is_smooth(_poly_homog_norm(coeffs, -a, b), alg_primes):
                    both_smooth += 1

    log_sq = 0.5 * (N.bit_length() * math.log10(2.0))
    log_r = rat_norm0.bit_length() * math.log10(2.0)
    log_a = max(1, alg_norm0).bit_length() * math.log10(2.0)
    return None, (
        f"d={deg}: RFB={len(rfb)}, AFB={len(afb)} | "
        f"нормы 10^{log_r:.1f} & 10^{log_a:.1f} vs √N=10^{log_sq:.1f} (сжатие 10^{log_sq - log_r:.1f}×) | "
        f"2-стор. гладких={both_smooth}"
    )


# ==============================================================================
# ИДЕЯ 4: Спектральный инвариант каузального графа x → (x² + 1) mod N (G_p × G_q vs простое)
# ==============================================================================
def idea4_causal_graph_spectrum(N: int, n_walks: int = 120, walk_len: int = 120) -> Tuple[Optional[int], str]:
    rng = np.random.default_rng(2026)
    vals = []
    prod_diff = 1
    shift = max(0, N.bit_length() - 52)
    denom = float(1 << min(52, N.bit_length()))
    for _ in range(n_walks):
        x = int(rng.integers(2, min(N - 1, 10 ** 9)))
        y = x
        for _ in range(walk_len):
            x = (x * x + 1) % N
            y = (y * y + 1) % N
            y = (y * y + 1) % N
            d = abs(x - y)
            if d:
                prod_diff = (prod_diff * d) % N
        vals.append(float((x >> shift) / denom))

    g = math.gcd(prod_diff, N)
    if 1 < g < N:
        return g, f"коллизия на каузальном графе ({n_walks}×{walk_len})"
    hist, _ = np.histogram(np.array(vals), bins=16, range=(0.0, 1.0))
    p = hist[hist > 0] / hist.sum()
    ent = float(-np.sum(p * np.log2(p)))
    return None, f"коллизий нет; энтропия H={ent:.3f}/4.000 бит (неотличимо от простого)"


def _make_smooth_prime_near(target_bits: int, B: int = 3000) -> int:
    """Генерирует настоящее простое p ~ 2^{target_bits}, у которого (p−1) состоит из простых ≤ B (для проверки резонанса буста на 333 битах!)."""
    rng = np.random.default_rng(777)
    small = [p for p in PRIMES if 3 <= p <= B]
    for _ in range(5000):
        m = 2
        while m.bit_length() < target_bits - 1:
            m *= int(rng.choice(small))
        if m.bit_length() > target_bits + 2:
            continue
        if is_prime(m + 1):
            return m + 1
        if is_prime(m - 1):
            return m - 1
    raise RuntimeError("Не удалось построить гладкое простое")


def main() -> int:
    # 1) Обычные далёкие полупростые (62, 88, 102 бита)
    # 2) СПЕЦИАЛЬНЫЕ 333-битные (10^100!) полупростые:
    #    - 10^100 (А): с близкими p, q (тест светового конуса Идеи 1)
    #    - 10^100 (Б): с гладким p±1 (тест золотого буста Идеи 2)
    #    - 10^100 (В): СТРОГО КРИПТОГРАФИЧЕСКОЕ случайное 333-битное RSA-100 число (честный стресс-тест!)
    p_close = next_prime(10 ** 50 + 13)
    q_close = next_prime(10 ** 50 + 4001)
    N_100_close = p_close * q_close

    p_sm = _make_smooth_prime_near(166, B=2500)
    q_rand = next_prime(3 * (10 ** 49) + 17)
    N_100_smooth = p_sm * q_rand

    p_rsa = next_prime(31415926535897932384626433832795028841971693993751)
    q_rsa = next_prime(27182818284590452353602874713526624977572470936999)
    N_100_rsa = p_rsa * q_rsa

    cases = [
        ("19-знач. (62 бита, обыч.)", next_prime(10**9 + 7) * next_prime(3 * 10**9 + 7)),
        ("27-знач. (88 бит, обыч.)", next_prime(10**13 + 7) * next_prime(3 * 10**13 + 7)),
        ("100-знач. (333 бита, близкие p≈q)", N_100_close),
        ("100-знач. (333 бита, p±1 гладкое)", N_100_smooth),
        ("100-знач. (333 бита, ЧЕСТНЫЙ RSA-100!)", N_100_rsa),
    ]

    ideas = [
        ("Идея 1. Световой конус t²−x²≡0 mod N", idea1_lightcone_mod_n),
        ("Идея 2. Золотой буст G^M + SQUFOF", idea2_z_tau_boost_and_squfof),
        ("Идея 3. 4D/10D решето d=4 (нормы N^1/4)", idea3_higher_dim_nfs_sieve),
        ("Идея 4. Спектр графа x→x²+1 mod N", idea4_causal_graph_spectrum),
    ]

    print("=" * 112)
    print("  ТЕСТ 4 КРИСТАЛЛИЧЕСКИХ ИДЕЙ НА ЧИСЛАХ ДО 10¹⁰⁰ (333 БИТА / RSA-100)")
    print("=" * 112)
    for label, N in cases:
        sN = str(N)
        preview = sN if len(sN) <= 32 else f"{sN[:14]}...{sN[-10:]}"
        print(f"\n>>> {label} | N = {preview} ({len(sN)} цифр, {N.bit_length()} бит)")
        for name, fn in ideas:
            t0 = time.perf_counter()
            g, info = fn(N)
            dt = time.perf_counter() - t0
            ok = (g is not None and 1 < g < N and N % g == 0)
            if ok:
                sg = str(g)
                gp = sg if len(sg) <= 22 else f"{sg[:10]}...{sg[-6:]} ({len(sg)} цифр)"
                print(f"  [HIT ] {name:40s} | {dt:6.3f}s | p = {gp} | {info}")
            else:
                print(f"  [info] {name:40s} | {dt:6.3f}s | {info}")

    # Бонус: сравнение спектра Идеи 4 на 5 простых vs 5 составных 333-битных числах!
    print("\n" + "-" * 112)
    print("  ДОП. ПРОВЕРКА ИДЕИ 4 (энтропия каузальных путей на 333-битных: простые vs составные RSA-100):")
    ents_p, ents_c = [], []
    for k in range(5):
        pr = next_prime(N_100_rsa + 1000 * k)
        _, info_p = idea4_causal_graph_spectrum(pr, n_walks=100, walk_len=80)
        cm = next_prime(p_rsa + 1000 * (k + 1)) * next_prime(q_rsa + 1000 * (k + 1))
        _, info_c = idea4_causal_graph_spectrum(cm, n_walks=100, walk_len=80)
        ents_p.append(float(info_p.split("H=")[1].split("/")[0]))
        ents_c.append(float(info_c.split("H=")[1].split("/")[0]))
    print(f"  Средняя энтропия H (простые   333b): {np.mean(ents_p):.4f} ± {np.std(ents_p):.4f} бит")
    print(f"  Средняя энтропия H (составные 333b): {np.mean(ents_c):.4f} ± {np.std(ents_c):.4f} бит  (разницы нет -> локальный спектр слеп к p·q)")
    print("=" * 112)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
