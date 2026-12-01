#!/usr/bin/env python3
"""Экспериментальная проверка 10 теорий резонанса на золотом кристалле Z[τ] для факторизации N = p·q."""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np


def _small_primes(limit: int) -> List[int]:
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p : limit + 1 : p] = b"\x00" * ((limit - p * p) // p + 1)
    return [i for i, v in enumerate(sieve) if v]


PRIMES_5000 = _small_primes(5000)


# T1: Резонанс золотого буста G^k mod N (матрица [[P,1],[1,0]], соб. знач. τ при P=1 -> порядок делит p±1)
def t1_golden_boost(N: int, B: int = 1200) -> Tuple[Optional[int], str]:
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

    for P in (1, 3, 5, 7):
        M = (P, 1, 1, 0)
        for p in PRIMES_5000:
            if p > B:
                break
            e = p
            while e * p <= B:
                e *= p
            M = mpow(M, e)
            g = math.gcd(M[1], N)
            if 1 < g < N:
                return g, f"p±1 резонанс (P={P}, p≤{p})"
    return None, f"p±1 не {B}-гладкое"


# T2: Локальный резонанс нормы Галуа Z[τ] (4N + 5b² = x² и Ферма вокруг √N)
def t2_galois_norm(N: int, steps: int = 3000) -> Tuple[Optional[int], str]:
    x0 = math.isqrt(N)
    if x0 * x0 < N:
        x0 += 1
    for s in range(steps):
        x = x0 + s
        y2 = x * x - N
        y = math.isqrt(y2)
        if y * y == y2:
            g = math.gcd(x - y, N)
            if 1 < g < N:
                return g, f"Ферма (шаг {s})"
    sols = []
    for b in range(1, steps):
        v = 4 * N + 5 * b * b
        x = math.isqrt(v)
        if x * x == v:
            sols.append((x, b))
            if len(sols) >= 2:
                g = math.gcd(abs(sols[0][0] * sols[1][1] - sols[1][0] * sols[0][1]), N)
                if 1 < g < N:
                    return g, f"2 нормы Z[τ]"
    return None, f"далеко от √N"


# Общий GF(2) решатель для теорий T3, T6, T8, T9
def _gf2_solve(N: int, fb: List[int], rels: List[Tuple[int, List[int], int]]) -> Optional[int]:
    n_fb = len(fb)
    basis: Dict[int, Tuple[int, int]] = {}
    for r_idx, (_, _, vmask) in enumerate(rels):
        cv, cc = vmask, 1 << r_idx
        while cv:
            piv = cv.bit_length() - 1
            if piv in basis:
                bv, bc = basis[piv]
                cv ^= bv
                cc ^= bc
            else:
                basis[piv] = (cv, cc)
                break
        if cv == 0:
            Xv = 1
            tot = [0] * n_fb
            cm = cc
            while cm:
                lsb = cm & -cm
                j = lsb.bit_length() - 1
                cm ^= lsb
                Xv = (Xv * rels[j][0]) % N
                ex = rels[j][1]
                for k in range(n_fb):
                    tot[k] += ex[k]
            Yv = 1
            for k in range(1, n_fb):
                if tot[k]:
                    Yv = (Yv * pow(fb[k], tot[k] // 2, N)) % N
            g = math.gcd((Xv - Yv) % N, N)
            if 1 < g < N:
                return g
    return None


def _cfrac_core(N: int, mult: int = 1, fb_size: int = 110, max_terms: int = 25000) -> Tuple[Optional[int], str]:
    kN = mult * N
    a0 = math.isqrt(kN)
    if a0 * a0 == kN:
        g = math.gcd(a0, N)
        return (g if 1 < g < N else None), "квадрат"
    fb = [-1]
    for p in PRIMES_5000:
        if p == 2 or pow(kN % p, (p - 1) // 2, p) == 1:
            fb.append(p)
            if len(fb) >= fb_size:
                break
    n_fb = len(fb)
    m, d, a = 0, 1, a0
    p2, p1 = 0, 1
    rels = []
    for i in range(max_terms):
        pc = (a * p1 + p2) % N
        p2, p1 = p1, pc
        m = d * a - m
        d = (kN - m * m) // d
        if d == 0:
            break
        a = (a0 + m) // d
        exps = [0] * n_fb
        if i % 2 == 0:
            exps[0] = 1
        rem = d
        for idx in range(1, n_fb):
            p = fb[idx]
            if rem % p == 0:
                while rem % p == 0:
                    rem //= p
                    exps[idx] += 1
                if rem == 1:
                    break
        if rem == 1:
            mask = 0
            for idx, e in enumerate(exps):
                if e & 1:
                    mask |= (1 << idx)
            rels.append((pc, exps, mask))
            if len(rels) >= n_fb + 10:
                break
    if len(rels) < 2:
        return None, f"мало гладк. ({len(rels)})"
    g = _gf2_solve(N, fb, rels)
    return (g, f"CFRAC(k={mult}): {len(rels)} рел.") if g else (None, f"трив. gcd ({len(rels)} рел.)")


# T3: Непрерывная дробь √N (CFRAC — малые вычеты окна тени)
def t3_cfrac(N: int) -> Tuple[Optional[int], str]:
    return _cfrac_core(N, mult=1, fb_size=120, max_terms=25000)


# T4: Волновой резонанс сумм Гаусса / ковёр Тальбота
def t4_gauss_talbot(N: int, M_waves: int = 24, max_probes: int = 3000) -> Tuple[Optional[int], str]:
    lim = min(math.isqrt(N), 3 + 2 * max_probes)
    ds = np.arange(3, lim + 1, 2, dtype=np.float64)
    if len(ds) == 0:
        return None, "пусто"
    ms = np.arange(1, M_waves + 1, dtype=np.float64)[:, None] ** 2
    phases = 2.0 * math.pi * ((ms * float(N)) / ds[None, :] % 1.0)
    S = np.abs(np.mean(np.exp(1j * phases), axis=0))
    idx = int(np.argmax(S))
    if S[idx] > 0.9999:
        d = int(ds[idx])
        if N % d == 0 and 1 < d < N:
            return d, f"пик Тальбота d={d}"
    return None, f"делитель > {lim} (нужно O(√N))"


# T5: Кривая 10D окна тени (Монтгомери-ECM — эллиптический резонанс в окне)
def t5_ecm_shadow_curve(N: int, B1: int = 1500, curves: int = 28) -> Tuple[Optional[int], str]:
    def xdbl(X, Z, a24):
        u, v = (X + Z) % N, (X - Z) % N
        u2, v2 = (u * u) % N, (v * v) % N
        diff = (u2 - v2) % N
        return (u2 * v2) % N, (diff * (v2 + a24 * diff)) % N

    def xadd(X1, Z1, X2, Z2, Xd, Zd):
        u = ((X1 - Z1) * (X2 + Z2)) % N
        v = ((X1 + Z1) * (X2 - Z2)) % N
        s, d = (u + v) % N, (u - v) % N
        return (Zd * s * s) % N, (Xd * d * d) % N

    def ladder(X0, Z0, k, a24):
        X1, Z1 = X0, Z0
        X2, Z2 = xdbl(X0, Z0, a24)
        for bit in bin(k)[3:]:
            if bit == "1":
                X1, Z1 = xadd(X1, Z1, X2, Z2, X0, Z0)
                X2, Z2 = xdbl(X2, Z2, a24)
            else:
                X2, Z2 = xadd(X1, Z1, X2, Z2, X0, Z0)
                X1, Z1 = xdbl(X1, Z1, a24)
        return X1, Z1

    for sig in range(6, 6 + curves):
        u, v = (sig * sig - 5) % N, (4 * sig) % N
        X, Z = pow(u, 3, N), pow(v, 3, N)
        den = (4 * X * v) % N
        g = math.gcd(den, N)
        if 1 < g < N:
            return g, f"ECM #{sig}"
        if g == N:
            continue
        a24 = (pow(v - u, 3, N) * (3 * u + v) * pow(den, -1, N)) % N
        for p in PRIMES_5000:
            if p > B1:
                break
            e = p
            while e * p <= B1:
                e *= p
            X, Z = ladder(X, Z, e, a24)
        g = math.gcd(Z, N)
        if 1 < g < N:
            return g, f"ECM-резонанс (кривая #{sig})"
    return None, f"не хватило {curves} кривых"


# T6: Решёточный резонанс Шнорра / LLL (короткие векторы в лог-решётке простых)
def t6_schnorr_lll(N: int, dim: int = 16) -> Tuple[Optional[int], str]:
    fb = PRIMES_5000[:dim]
    scale = 10 ** 6
    m = dim + 1
    B = np.zeros((m, m), dtype=object)
    for i in range(dim):
        B[i, i] = int(round(10.0 * math.sqrt(i + 1)))
        B[i, dim] = int(round(scale * math.log(fb[i])))
    B[dim, dim] = int(round(scale * math.log(N)))
    Bf = np.array([[float(B[i, j]) for j in range(m)] for i in range(m)])

    def gs(M):
        ortho, mu, n2 = np.zeros_like(M), np.zeros((m, m)), np.zeros(m)
        for i in range(m):
            v = M[i].copy()
            for j in range(i):
                if n2[j] > 1e-18:
                    mu[i, j] = float(np.dot(M[i], ortho[j]) / n2[j])
                    v -= mu[i, j] * ortho[j]
            ortho[i], n2[i] = v, float(np.dot(v, v))
        return ortho, mu, n2

    _, mu, n2 = gs(Bf)
    k, iters = 1, 0
    while k < m and iters < 300:
        iters += 1
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                q = int(round(mu[k, j]))
                B[k], Bf[k] = B[k] - q * B[j], Bf[k] - q * Bf[j]
                _, mu, n2 = gs(Bf)
        if n2[k] >= (0.75 - mu[k, k - 1] ** 2) * n2[k - 1]:
            k += 1
        else:
            B[[k, k - 1]], Bf[[k, k - 1]] = B[[k - 1, k]], Bf[[k - 1, k]]
            _, mu, n2 = gs(Bf)
            k = max(k - 1, 1)

    hits = 0
    for row in B:
        u, v, ok = 1, 1, True
        for i in range(dim):
            e_i = int(round(float(row[i]) / (10.0 * math.sqrt(i + 1))))
            if abs(e_i) > 10:
                ok = False
                break
            if e_i > 0:
                u *= fb[i] ** e_i
            elif e_i < 0:
                v *= fb[i] ** (-e_i)
        if not ok or u == v:
            continue
        diff = abs(u - v * N)
        if diff == 0:
            continue
        g = math.gcd(diff, N)
        if 1 < g < N:
            return g, "LLL прямой gcd"
        rem = diff
        for p in PRIMES_5000[:40]:
            while rem % p == 0:
                rem //= p
        if rem == 1:
            hits += 1
    return None, f"гладких LLL-пар: {hits} (нужно >{dim+1})"


# T7: Причинный цикл на графе кристалла (Поллард-ρ Брента: O(N^{1/4})!)
def t7_causal_cycle_rho(N: int, max_steps: int = 80000) -> Tuple[Optional[int], str]:
    """Цикл в отображении f(x) = (x² + c) mod N (метод Брента, O(√p) = O(N^{1/4}))."""
    for c in (1, 3, 5, 7):
        y, r, q, m = 2, 1, 1, 128
        g, ys = 1, 2
        steps = 0
        while g == 1 and steps < max_steps:
            x = y
            for _ in range(r):
                y = (y * y + c) % N
            k = 0
            while k < r and g == 1:
                ys = y
                lim = min(m, r - k)
                for _ in range(lim):
                    y = (y * y + c) % N
                    q = (q * abs(x - y)) % N
                g = math.gcd(q, N)
                k += lim
                steps += lim
            r <<= 1
        if g == N:
            while True:
                ys = (ys * ys + c) % N
                g = math.gcd(abs(x - ys), N)
                if g > 1:
                    break
        if 1 < g < N:
            return g, f"цикл-резонанс (c={c}, {steps} шагов)"
    return None, f"цикл > {max_steps} шагов"


# T8: Решето золотой параболы Q(x) = (x + ⌊√N⌋)² − N (Quadratic Sieve — классический лидер для 20..60 цифр!)
def t8_quadratic_sieve(N: int, fb_size: int = 120, sieve_half: int = 18000) -> Tuple[Optional[int], str]:
    """Квадратичное решето вокруг √N: просеиваем log Q(x) по факторной базе и решаем GF(2)."""
    sq = math.isqrt(N)
    if sq * sq == N:
        return sq, "квадрат"
    fb = [-1]
    for p in PRIMES_5000:
        if p == 2 or pow(N % p, (p - 1) // 2, p) == 1:
            fb.append(p)
            if len(fb) >= fb_size:
                break
    n_fb = len(fb)

    # Быстрый поиск корней (x + sq)² ≡ N (mod p) — Тонелли–Шэнкс для простых p
    def sqrt_mod(a: int, p: int) -> Optional[int]:
        a %= p
        if p == 2:
            return a
        if a == 0:
            return 0
        if p % 4 == 3:
            return pow(a, (p + 1) // 4, p)
        q_s, s_s = p - 1, 0
        while (q_s & 1) == 0:
            q_s >>= 1
            s_s += 1
        z = 2
        while pow(z, (p - 1) // 2, p) != p - 1:
            z += 1
        m_s, c_s, t_s, r_s = s_s, pow(z, q_s, p), pow(a, q_s, p), pow(a, (q_s + 1) // 2, p)
        while t_s != 1:
            t2, i_s = t_s, 0
            while t2 != 1:
                t2 = (t2 * t2) % p
                i_s += 1
            b_s = pow(c_s, 1 << (m_s - i_s - 1), p)
            m_s, c_s, t_s, r_s = i_s, (b_s * b_s) % p, (t_s * b_s * b_s) % p, (r_s * b_s) % p
        return r_s

    size = 2 * sieve_half + 1
    logs = np.zeros(size, dtype=np.float32)
    for idx in range(1, n_fb):
        p = fb[idx]
        rt = sqrt_mod(N, p)
        if rt is None:
            continue
        lp = np.float32(math.log(p))
        roots = [rt] if (p == 2 or rt == 0) else [rt, p - rt]
        for r0 in roots:
            start = (r0 - (sq - sieve_half)) % p
            logs[start::p] += lp

    # Порог гладкости: log(Q(x)) ≈ log(2 * sq * |x|) − запас
    target_log = math.log(max(2.0, 2.0 * float(sq) * (sieve_half * 0.5))) - math.log(fb[-1]) * 1.4
    cands = np.nonzero(logs >= target_log)[0]

    rels = []
    for pos in cands:
        x = int(pos) - sieve_half
        X_val = sq + x
        val = X_val * X_val - N
        if val == 0:
            continue
        exps = [0] * n_fb
        if val < 0:
            exps[0] = 1
            rem = -val
        else:
            rem = val
        for idx in range(1, n_fb):
            p = fb[idx]
            if rem % p == 0:
                while rem % p == 0:
                    rem //= p
                    exps[idx] += 1
                if rem == 1:
                    break
        if rem == 1:
            mask = 0
            for idx, e in enumerate(exps):
                if e & 1:
                    mask |= (1 << idx)
            rels.append((X_val % N, exps, mask))
            if len(rels) >= n_fb + 12:
                break

    if len(rels) < 2:
        return None, f"мало гладк. QS ({len(rels)}/{n_fb})"
    g = _gf2_solve(N, fb, rels)
    return (g, f"QS-решето ({len(rels)} гладк., fb={n_fb})") if g else (None, f"трив. gcd ({len(rels)} рел.)")


# T9: Золотое кольцо Z[τ] — CFRAC на поле Q(√5) (k = 5, 5N -> алгебраические единицы Z[τ]!)
def t9_golden_ring_5n(N: int) -> Tuple[Optional[int], str]:
    if N % 5 == 0:
        return 5, "делится на 5"
    return _cfrac_core(N, mult=5, fb_size=120, max_terms=25000)


# T10: Спектральное FFT по фазам a^x mod N (классический Фурье-анализ орбиты на окне 65536)
def t10_classical_fft_orbit(N: int, M_fft: int = 65536) -> Tuple[Optional[int], str]:
    """Классический FFT по M=65536 шагам орбиты z_x = exp(2πi · (a^x mod N) / N)."""
    a = 2 if N % 2 else 3
    if math.gcd(a, N) > 1:
        return math.gcd(a, N), "прямой gcd"
    seq = np.empty(M_fft, dtype=np.complex128)
    v = 1
    invN = 2.0 * math.pi / float(N)
    for x in range(M_fft):
        seq[x] = complex(math.cos(v * invN), math.sin(v * invN))
        v = (v * a) % N
        if v == 1 and x > 0:
            r = x + 1
            if r % 2 == 0 and pow(a, r // 2, N) != N - 1:
                g = math.gcd(pow(a, r // 2, N) - 1, N)
                if 1 < g < N:
                    return g, f"прямой период орбиты r={r}"
    spec = np.abs(np.fft.fft(seq)) ** 2
    spec[0] = 0.0
    k_peak = int(np.argmax(spec))
    # Проверяем знаменатель пика k_peak / M_fft
    import fractions
    fr = fractions.Fraction(k_peak, M_fft).limit_denominator(M_fft)
    r = fr.denominator
    if r > 1 and r % 2 == 0 and pow(a, r, N) == 1:
        g = math.gcd(pow(a, r // 2, N) - 1, N)
        if 1 < g < N:
            return g, f"FFT-пик r={r}"
    return None, f"период > {M_fft} (спектр = белый шум)"


def main() -> int:
    # Набор строго проверенных истинных полупростых чисел (оба множителя простые, далёкие, от 6 до 31 цифры!)
    cases = [
        ("6-знач. (20 бит)", 991 * 997),
        ("9-знач. (30 бит)", 31_607 * 31_627),
        ("15-знач. (50 бит)", 10_000_019 * 99_999_989),
        ("19-знач. (62 бита)", 1_000_000_007 * 3_000_000_019),
        ("23-знач. (75 бит)", 100_000_000_019 * 300_000_000_077),
        ("27-знач. (88 бит)", 10_000_000_000_037 * 30_000_000_000_011),
        ("31-знач. (102 бита)", 1_000_000_000_000_037 * 3_000_000_000_000_037),
    ]

    theories = [
        ("T1. Золотой буст G^k (p±1)", lambda n: t1_golden_boost(n, B=2500)),
        ("T2. Норма Галуа Z[τ] / Ферма", t2_galois_norm),
        ("T3. Непр. дробь √N (CFRAC)", lambda n: _cfrac_core(n, mult=1, fb_size=260, max_terms=80000)),
        ("T4. Суммы Гаусса / Тальбот", t4_gauss_talbot),
        ("T5. Кривая окна (ECM)", lambda n: t5_ecm_shadow_curve(n, B1=12000, curves=80)),
        ("T6. Решётка Шнорра (LLL)", t6_schnorr_lll),
        ("T7. Причинный цикл (Поллард-ρ)", lambda n: t7_causal_cycle_rho(n, max_steps=120000)),
        ("T8. Золотая парабола (QS)", t8_quadratic_sieve),
        ("T9. Кольцо Z[τ] (CFRAC 5N)", lambda n: _cfrac_core(n, mult=5, fb_size=450, max_terms=180000)),
        ("T10. Классич. FFT орбиты", t10_classical_fft_orbit),
    ]

    print("=" * 108)
    print("  БЛИЦ-ТУРНИР 10 ТЕОРИЙ РЕЗОНАНСА НА КРИСТАЛЛЕ Z[τ] (от 10⁶ до 10³⁰)")
    print("=" * 108)

    summary = {name: [0, 0] for name, _ in theories}
    for label, N in cases:
        print(f"\n>>> Цель: {label} | N = {N} ({len(str(N))} цифр, {N.bit_length()} бит)")
        for name, fn in theories:
            t0 = time.perf_counter()
            g, info = fn(N)
            dt = time.perf_counter() - t0
            ok = (g is not None and 1 < g < N and N % g == 0)
            summary[name][1] += 1
            if ok:
                summary[name][0] += 1
                print(f"  [HIT ] {name:32s} | {dt:6.3f}s | {g} × {N // g} | {info}")
            else:
                print(f"  [miss] {name:32s} | {dt:6.3f}s | {info}")

    print("\n" + "=" * 108)
    print("  ИТОГОВЫЙ РЕЙТИНГ 10 ТЕОРИЙ:")
    print("=" * 108)
    for name, (hits, tot) in sorted(summary.items(), key=lambda kv: -kv[1][0]):
        bar = "█" * hits + "·" * (tot - hits)
        print(f"  {name:34s} : {hits}/{tot}  [{bar}]")
    print("=" * 108)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
