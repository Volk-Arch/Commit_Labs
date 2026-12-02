"""12-ядерный SIQS (Self-Initializing Quadratic Sieve) с кодом Грея на Numba JIT.

Главное ускорение:
  - выбираем факторизованное a = q₁·q₂·...·q_s из простых факторной базы -> сразу 2^{s-1} полиномов;
  - переход между полиномами по коду Грея: корни обновляются простым сложением ±Bainv[v] (без инверсий);
  - все 2^{s-1} полиномов просеиваются ПАРАЛЛЕЛЬНО на всех 12 ядрах CPU через `@njit(parallel=True)`.
"""
from __future__ import annotations

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from numba import njit, prange

from .crystal_factor import _PRIMES_CACHE, _choose_ks_multiplier, _gf2_nullspace, _sqrt_mod_prime, is_prime


@njit(cache=True)
def _siqs_gray_roots(
    fb_p: np.ndarray,
    fb_sqrt: np.ndarray,
    a_mod_p: np.ndarray,
    b0_mod_p: np.ndarray,
    b_delta_mod_p: np.ndarray,
    M: int,
    n_polys: int,
) -> Tuple[np.ndarray, np.ndarray]:
    n_fb = len(fb_p)
    r1 = np.empty((n_polys, n_fb), dtype=np.int32)
    r2 = np.empty((n_polys, n_fb), dtype=np.int32)
    s_m1 = b_delta_mod_p.shape[0]
    Bainv = np.empty((s_m1, n_fb), dtype=np.int32)

    for i in range(n_fb):
        p = fb_p[i]
        am = a_mod_p[i]
        if am == 0:
            r1[0, i] = -1
            r2[0, i] = -1
            for j in range(s_m1):
                Bainv[j, i] = 0
            continue
        t0, t1 = 0, 1
        rr0, rr1 = p, am
        while rr1 != 0:
            q = rr0 // rr1
            rr0, rr1 = rr1, rr0 - q * rr1
            t0, t1 = t1, t0 - q * t1
        inv_a = t0 + p if t0 < 0 else t0
        sq = fb_sqrt[i]
        bm = b0_mod_p[i]
        d1 = (sq - bm) % p
        if d1 < 0:
            d1 += p
        d2 = (-sq - bm) % p
        if d2 < 0:
            d2 += p
        r1[0, i] = ((d1 * inv_a) % p + M) % p
        x2 = ((d2 * inv_a) % p + M) % p
        r2[0, i] = x2 if x2 != r1[0, i] else -1
        for j in range(s_m1):
            Bainv[j, i] = (2 * b_delta_mod_p[j, i] * inv_a) % p

    for k in range(1, n_polys):
        v = 0
        tmp = k
        while (tmp & 1) == 0:
            tmp >>= 1
            v += 1
        add_sign = ((k >> (v + 1)) & 1) == 0
        for i in range(n_fb):
            p = fb_p[i]
            x1 = r1[k - 1, i]
            if x1 < 0:
                r1[k, i] = -1
                r2[k, i] = -1
                continue
            step = Bainv[v, i]
            if add_sign:
                nx1 = x1 + step
                if nx1 >= p:
                    nx1 -= p
                r1[k, i] = nx1
                x2 = r2[k - 1, i]
                if x2 >= 0:
                    nx2 = x2 + step
                    if nx2 >= p:
                        nx2 -= p
                    r2[k, i] = nx2
                else:
                    r2[k, i] = -1
            else:
                nx1 = x1 - step
                if nx1 < 0:
                    nx1 += p
                r1[k, i] = nx1
                x2 = r2[k - 1, i]
                if x2 >= 0:
                    nx2 = x2 - step
                    if nx2 < 0:
                        nx2 += p
                    r2[k, i] = nx2
                else:
                    r2[k, i] = -1
    return r1, r2


@njit(parallel=True, cache=True)
def _siqs_sieve_and_extract_parallel(
    fb_p: np.ndarray,
    fb_log: np.ndarray,
    r1: np.ndarray,
    r2: np.ndarray,
    M: int,
    thresh: int,
    max_per_poly: int,
    max_divs: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """12-ядерное L1-кэш просеивание (32 КБ uint8) + ТОЧНОЕ извлечение делящих простых по совпадению корней!"""
    n_polys = r1.shape[0]
    n_fb = len(fb_p)
    size = 2 * M + 1
    out_x = np.empty((n_polys, max_per_poly), dtype=np.int32)
    out_cnt = np.zeros(n_polys, dtype=np.int32)
    out_divs = np.empty((n_polys, max_per_poly, max_divs), dtype=np.int32)
    out_ndivs = np.zeros((n_polys, max_per_poly), dtype=np.int16)

    BLOCK = 32768
    for k in prange(n_polys):
        pos = 0
        c1 = np.empty(n_fb, dtype=np.int32)
        c2 = np.empty(n_fb, dtype=np.int32)
        for i in range(n_fb):
            c1[i] = r1[k, i]
            c2[i] = r2[k, i]

        acc = np.empty(BLOCK, dtype=np.uint8)
        b_start = 0
        while b_start < size:
            b_end = b_start + BLOCK
            if b_end > size:
                b_end = size
            blen = b_end - b_start
            for j in range(blen):
                acc[j] = 0
            for i in range(n_fb):
                p = fb_p[i]
                lp = fb_log[i]
                idx1 = c1[i]
                if idx1 >= 0:
                    while idx1 < b_end:
                        acc[idx1 - b_start] += lp
                        idx1 += p
                    c1[i] = idx1
                idx2 = c2[i]
                if idx2 >= 0:
                    while idx2 < b_end:
                        acc[idx2 - b_start] += lp
                        idx2 += p
                    c2[i] = idx2
            for j in range(blen):
                if acc[j] >= thresh:
                    if pos < max_per_poly:
                        out_x[k, pos] = b_start + j
                        pos += 1
            b_start = b_end

        if pos > 0:
            for c_idx in range(pos):
                out_ndivs[k, c_idx] = 0
            for i in range(n_fb):
                p = fb_p[i]
                x1 = r1[k, i]
                if x1 < 0:
                    continue
                x2 = r2[k, i]
                for c_idx in range(pos):
                    rem_p = out_x[k, c_idx] % p
                    if rem_p == x1 or rem_p == x2:
                        nd = out_ndivs[k, c_idx]
                        if nd < max_divs:
                            out_divs[k, c_idx, nd] = i
                            out_ndivs[k, c_idx] = nd + 1
            for c_idx in range(pos):
                out_x[k, c_idx] -= M
        out_cnt[k] = pos
    return out_x, out_cnt, out_divs, out_ndivs


@njit(cache=True)
def _gf2_solve_uint64(rows_mat: np.ndarray, n_cols: int) -> Tuple[np.ndarray, int]:
    """Сверхбыстрое битово-упакованное исключение Гаусса над GF(2) на uint64-словах в Numba!
    Возвращает матрицу битовых масок зависимостей (deps_comb, n_deps)."""
    n_rows, n_words = rows_mat.shape
    c_words = (n_rows + 63) // 64
    comb = np.zeros((n_rows, c_words), dtype=np.uint64)
    for r in range(n_rows):
        comb[r, r >> 6] = np.uint64(1) << np.uint64(r & 63)

    piv_row = np.full(n_cols, -1, dtype=np.int32)
    deps = np.zeros((min(64, n_rows), c_words), dtype=np.uint64)
    n_deps = 0

    for r in range(n_rows):
        # Находим старший единичный бит строки r и гасим уже известными пивотами
        reduced = False
        while True:
            top_bit = -1
            for w in range(n_words - 1, -1, -1):
                val = rows_mat[r, w]
                if val != 0:
                    # Поиск старшего бита в uint64
                    b = 63
                    while ((val >> np.uint64(b)) & np.uint64(1)) == 0:
                        b -= 1
                    top_bit = (w << 6) + b
                    break
            if top_bit < 0:
                reduced = True
                break
            pr = piv_row[top_bit]
            if pr >= 0:
                for w in range(n_words):
                    rows_mat[r, w] ^= rows_mat[pr, w]
                for w in range(c_words):
                    comb[r, w] ^= comb[pr, w]
            else:
                piv_row[top_bit] = r
                break
        if reduced and n_deps < deps.shape[0]:
            for w in range(c_words):
                deps[n_deps, w] = comb[r, w]
            n_deps += 1
            if n_deps >= 48:
                break
    return deps, n_deps


def _pick_siqs_a(
    fb: List[int],
    fb_sqrt: List[int],
    target_a: int,
    rng: np.random.Generator,
) -> Tuple[int, List[int], List[int]]:
    lo = 0
    while lo < len(fb) and fb[lo] < 350:
        lo += 1
    hi = len(fb)
    while hi > lo + 16 and fb[hi - 1] > 18_000:
        hi -= 1
    if hi - lo < 10:
        lo = max(1, len(fb) // 3)
        hi = len(fb)

    mid_p = fb[(lo + hi) // 2]
    s = max(4, min(9, int(round(math.log(max(10, target_a)) / math.log(max(3, mid_p))))))
    best_err = 1e100
    best_idx: List[int] = []
    for _ in range(12):
        chosen = [int(x) for x in rng.choice(range(lo, hi), size=s - 1, replace=False)]
        prod = 1
        for idx in chosen:
            prod *= fb[idx]
        need = max(fb[lo], target_a // max(1, prod))
        l2, r2 = lo, hi - 1
        while l2 < r2:
            m2 = (l2 + r2) // 2
            if fb[m2] < need:
                l2 = m2 + 1
            else:
                r2 = m2
        last_idx = l2
        while last_idx in chosen and last_idx + 1 < hi:
            last_idx += 1
        while last_idx in chosen and last_idx - 1 >= lo:
            last_idx -= 1
        cand = sorted(chosen + [last_idx])
        a_val = prod * fb[last_idx]
        err = abs(math.log(max(1, a_val)) - math.log(max(1, target_a)))
        if err < best_err:
            best_err = err
            best_idx = cand
    a_val = 1
    for idx in best_idx:
        a_val *= fb[idx]
    return a_val, best_idx, [fb_sqrt[i] for i in best_idx]


def _siqs_setup_fb(N: int) -> Tuple[int, int, int, int, int, List[int], List[int], Optional[int]]:
    digits = len(str(N))
    if digits <= 28:
        B, M, slack = 3200, 18_000, 26
    elif digits <= 36:
        B, M, slack = 10_000, 36_000, 32
    elif digits <= 44:
        B, M, slack = 26_000, 56_000, 38
    elif digits <= 52:
        B, M, slack = 54_000, 82_000, 44
    elif digits <= 58:
        B, M, slack = 90_000, 110_000, 48
    elif digits <= 64:
        B, M, slack = 140_000, 145_000, 52
    elif digits <= 68:
        B, M, slack = 210_000, 190_000, 56
    elif digits <= 74:
        B, M, slack = 320_000, 240_000, 62
    elif digits <= 80:
        B, M, slack = 420_000, 290_000, 68
    else:
        B, M, slack = 520_000, 340_000, 72

    k = _choose_ks_multiplier(N)
    kN = k * N
    fb: List[int] = [2]
    fb_sqrt: List[int] = [kN & 1]
    for p in _PRIMES_CACHE[1:]:
        if p > B:
            break
        if kN % p == 0:
            g = math.gcd(p, N)
            if 1 < g < N:
                return k, kN, B, M, slack, fb, fb_sqrt, g
            continue
        r = _sqrt_mod_prime(kN, p)
        if r is not None:
            fb.append(p)
            fb_sqrt.append(r)
    return k, kN, B, M, slack, fb, fb_sqrt, None


def _pollard_rho_small(n: int, max_steps: int = 2500) -> Optional[int]:
    """Сверхбыстрый расщепитель 2-Large-Prime кофактора (< 10^14) на два простых p1 * p2."""
    if n < 4 or is_prime(n):
        return None
    if (n & 1) == 0:
        return 2
    for c in (1, 3, 5):
        x, y, d = 2, 2, 1
        steps = 0
        while d == 1 and steps < max_steps:
            # Батчинг по 24 шага (меньше gcd)
            prod = 1
            for _ in range(24):
                x = (x * x + c) % n
                y = (y * y + c) % n
                y = (y * y + c) % n
                prod = (prod * abs(x - y)) % n
                steps += 1
            d = math.gcd(prod, n)
        if 1 < d < n:
            return d
    return None


class _TwoLPGraph:
    """Граф теневых резонансов 1-Large-Prime и 2-Large-Prime (Поколение 3) через Union-Find с корнями."""

    def __init__(self, N: int) -> None:
        self.N = N
        # 1-LP словарь (O(1) доступ без обхода графа!) + 2-LP граф (только для пар больших простых)
        self.lp1: Dict[int, Tuple[int, bool, List[Tuple[int, int]]]] = {}
        self.parent: Dict[int, int] = {1: 1}
        self.adj: Dict[int, List[Tuple[int, int, bool, List[Tuple[int, int]]]]] = {1: []}

    def _find(self, u: int) -> int:
        if u not in self.parent:
            self.parent[u] = u
            self.adj[u] = []
            return u
        while self.parent[u] != u:
            self.parent[u] = self.parent[self.parent[u]]
            u = self.parent[u]
        return u

    def _bfs_path(self, src: int, dst: int) -> Optional[List[Tuple[int, int, bool, List[Tuple[int, int]]]]]:
        prev: Dict[int, Tuple[int, int, bool, List[Tuple[int, int]]]] = {}
        queue = [src]
        visited = {src}
        head = 0
        while head < len(queue):
            u = queue[head]
            head += 1
            if u == dst:
                path = []
                cur = dst
                while cur != src:
                    p_node, x_e, n_e, f_e = prev[cur]
                    path.append((cur, x_e, n_e, f_e))
                    cur = p_node
                return path
            for v, x_e, n_e, f_e in self.adj.get(u, ()):
                if v not in visited:
                    visited.add(v)
                    prev[v] = (u, x_e, n_e, f_e)
                    queue.append(v)
        return None

    def add_1lp(
        self,
        lp: int,
        X: int,
        neg: bool,
        facs: List[Tuple[int, int]],
    ) -> Optional[Tuple[int, bool, List[Tuple[int, int]]]]:
        """O(1) склейка 1-LP (и автоматическая связка с 2-LP графом через корень 1)."""
        if lp in self.lp1:
            X0, neg0, f0 = self.lp1[lp]
            g = math.gcd(lp, self.N)
            if 1 < g < self.N:
                return (g, False, [])
            inv_lp = pow(lp, -1, self.N)
            return (X * X0 * inv_lp) % self.N, (neg ^ neg0), (facs + f0)
        self.lp1[lp] = (X, neg, facs)
        return self.add_edge(1, lp, X, neg, facs)

    def add_edge(
        self,
        u: int,
        v: int,
        X: int,
        neg: bool,
        facs: List[Tuple[int, int]],
    ) -> Optional[Tuple[int, bool, List[Tuple[int, int]]]]:
        """Добавляет ребро (u, v) (для 1-LP u=1, v=lp; для 2-LP u=lp1, v=lp2).
        Если u и v уже в одной компоненте — замыкается ЦИКЛ и немедленно возвращается ПОЛНОЕ отношение!"""
        ru = self._find(u)
        rv = self._find(v)
        if ru == rv:
            # Замкнулся цикл! Проходим короткий путь u -> v и сокращаем ВСЕ промежуточные большие простые!
            path = self._bfs_path(u, v)
            if path is None:
                return None
            # На каждом внутреннем узле w пути простая вершина встречается ровно дважды -> делим X на w (mod N)!
            tot_x = X
            tot_neg = neg
            tot_facs = list(facs)
            denom = 1
            if u != 1:
                denom = (denom * u) % self.N
            if v != 1:
                denom = (denom * v) % self.N
            for node, x_e, n_e, f_e in path:
                tot_x = (tot_x * x_e) % self.N
                tot_neg ^= n_e
                tot_facs.extend(f_e)
                if node != 1 and node != v:
                    denom = (denom * node) % self.N
            if denom != 1:
                g = math.gcd(denom, self.N)
                if 1 < g < self.N:
                    return (g, False, [])  # Прямой делитель N! (сигнал через пустой facs)
                tot_x = (tot_x * pow(denom, -1, self.N)) % self.N
            return tot_x, tot_neg, tot_facs
        # Объединяем компоненты
        if ru == 1:
            self.parent[rv] = 1
        elif rv == 1:
            self.parent[ru] = 1
        else:
            self.parent[rv] = ru
        self.adj[u].append((v, X, neg, facs))
        self.adj[v].append((u, X, neg, facs))
        return None


def stage3_siqs_parallel(N: int, timeout_s: float = 90.0) -> Tuple[Optional[int], str]:
    """12-ядерный SIQS v3: 3-поколенная иерархия простых + 32КБ L1 uint8-решето + Numba-извлечение + uint64 GF(2)."""
    t_start = time.perf_counter()
    k, kN, B, M, slack, fb, fb_sqrt, direct_g = _siqs_setup_fb(N)
    if direct_g is not None:
        return direct_g, f"Слой 3 (SIQS прямой делитель p={direct_g})"

    n_fb = len(fb)
    # Поколение 1 (лёгкие простые p < 32): не засоряют L1-кэш, делятся мгновенно!
    start_sieve = 0
    while start_sieve < n_fb and fb[start_sieve] < 32:
        start_sieve += 1

    small_fb = [(i, fb[i]) for i in range(start_sieve)]
    fb_p_i64 = np.array(fb[start_sieve:], dtype=np.int64)
    fb_p_i32 = fb_p_i64.astype(np.int32)
    fb_sq_i64 = np.array(fb_sqrt[start_sieve:], dtype=np.int64)
    fb_log_u8 = np.array([max(1, int(round(math.log2(p)))) for p in fb[start_sieve:]], dtype=np.uint8)

    LP_MAX = min(B * 120, B * B)
    LP2_MAX = min(B * B * 20, 10 ** 15)
    target_a = max(1000, math.isqrt(2 * kN) // max(1, M))
    est_bits = int(round(math.log2(M) + 0.5 * kN.bit_length() - 1.0))
    thresh = max(8, min(220, est_bits - slack))

    rels_x: List[int] = []
    rels_neg: List[bool] = []
    rels_facs: List[List[Tuple[int, int]]] = []
    lp_graph = _TwoLPGraph(N)
    need_rels = n_fb + 24

    # Поколение 2: просеиваем на GPU/CPU только простые p >= 32 (средний слой)
    # И сохраняем в графе 2-LP только те 2-LP, где rem < LP2_MAX и rem составное!
    # Для 78+ цифр снимаем избыточные проверки 2-LP при rem <= LP_MAX (они идут в O(1) 1-LP)
    is_large = len(str(N)) >= 66
    rng = np.random.default_rng(2026)
    seen_a = set()
    polys_done, full_cnt, lp1_merged, lp2_merged = 0, 0, 0, 0

    while len(rels_x) < need_rels:
        if time.perf_counter() - t_start > timeout_s:
            return None, (
                f"SIQS-12T v4 (k={k}, B={B}, полин={polys_done}, "
                f"отнош={len(rels_x)}/{need_rels} [full={full_cnt}, 1LP={lp1_merged}, 2LP={lp2_merged}], таймаут {timeout_s:.0f}s)"
            )
        a, q_idx, q_sq = _pick_siqs_a(fb, fb_sqrt, target_a, rng)
        if a in seen_a:
            continue
        seen_a.add(a)
        s = len(q_idx)
        n_polys = 1 << (s - 1)

        B_vec: List[int] = []
        for j, idx_q in enumerate(q_idx):
            q = fb[idx_q]
            aq = a // q
            gamma = (q_sq[j] * pow(aq % q, -1, q)) % q
            if gamma > q // 2:
                gamma = q - gamma
            B_vec.append(aq * gamma)

        b_list: List[int] = [sum(B_vec)]
        for kk in range(1, n_polys):
            v = (kk & -kk).bit_length() - 1
            sign = -1 if ((kk >> (v + 1)) & 1) == 0 else 1
            b_list.append(b_list[-1] + 2 * sign * B_vec[v + 1])

        a_mod = np.array([a % int(p) for p in fb_p_i64], dtype=np.int64)
        b0_mod = np.array([b_list[0] % int(p) for p in fb_p_i64], dtype=np.int64)
        b_delta_mod = np.empty((s - 1, len(fb_p_i64)), dtype=np.int64)
        for j in range(s - 1):
            bv = B_vec[j + 1]
            b_delta_mod[j] = [bv % int(p) for p in fb_p_i64]

        r1, r2 = _siqs_gray_roots(fb_p_i64, fb_sq_i64, a_mod, b0_mod, b_delta_mod, M, n_polys)
        out_x, out_cnt, out_divs, out_ndivs = _siqs_sieve_and_extract_parallel(
            fb_p_i32, fb_log_u8, r1, r2, M, thresh, 256, 36
        )
        polys_done += n_polys
        a_facs = [(idx_q, 1) for idx_q in q_idx]

        for kk in range(n_polys):
            cnt_k = int(out_cnt[kk])
            if cnt_k == 0:
                continue
            b = b_list[kk]
            c = (b * b - kN) // a
            for pos in range(cnt_k):
                x = int(out_x[kk, pos])
                val = (a * x + 2 * b) * x + c
                if val == 0:
                    continue
                neg = val < 0
                rem = -val if neg else val
                facs: List[Tuple[int, int]] = list(a_facs)

                for idx_p, p in small_fb:
                    if rem % p == 0:
                        cnt = 0
                        while rem % p == 0:
                            rem //= p
                            cnt += 1
                        facs.append((idx_p, cnt))
                        if rem == 1:
                            break
                if rem > 1:
                    nd = int(out_ndivs[kk, pos])
                    for d_i in range(nd):
                        idx_p = start_sieve + int(out_divs[kk, pos, d_i])
                        p = fb[idx_p]
                        if rem % p == 0:
                            cnt = 0
                            while rem % p == 0:
                                rem //= p
                                cnt += 1
                            facs.append((idx_p, cnt))
                            if rem == 1:
                                break
                if rem == 1:
                    rels_x.append((a * x + b) % N)
                    rels_neg.append(neg)
                    rels_facs.append(facs)
                    full_cnt += 1
                elif rem <= LP_MAX:
                    X = (a * x + b) % N
                    res = lp_graph.add_1lp(rem, X, neg, facs)
                    if res is not None:
                        rx, rneg, rfacs = res
                        if not rfacs:
                            return rx, f"Слой 3 (SIQS-12T v4 LP-делитель p={rx})"
                        rels_x.append(rx)
                        rels_neg.append(rneg)
                        rels_facs.append(rfacs)
                        lp1_merged += 1
                elif rem <= LP2_MAX and is_large:
                    # Поколение 3 (2-Large-Prime): расщепляем составной кофактор rem = p1 * p2
                    f1 = _pollard_rho_small(rem, max_steps=350)
                    if f1 is not None:
                        f2 = rem // f1
                        if f1 <= LP_MAX and f2 <= LP_MAX and is_prime(f1) and is_prime(f2):
                            X = (a * x + b) % N
                            if f1 == f2:
                                inv_f = pow(f1, -1, N)
                                rels_x.append((X * inv_f) % N)
                                rels_neg.append(neg)
                                rels_facs.append(facs)
                                lp2_merged += 1
                            else:
                                res = lp_graph.add_edge(f1, f2, X, neg, facs)
                                if res is not None:
                                    rx, rneg, rfacs = res
                                    if not rfacs:
                                        return rx, f"Слой 3 (SIQS-12T v4 2LP-делитель p={rx})"
                                    rels_x.append(rx)
                                    rels_neg.append(rneg)
                                    rels_facs.append(rfacs)
                                    lp2_merged += 1
            if len(rels_x) >= need_rels:
                break
    t_sieve_end = time.perf_counter()
    n_rows = len(rels_x)
    n_cols = n_fb + 1
    n_words = (n_cols + 63) // 64
    mat = np.zeros((n_rows, n_words), dtype=np.uint64)
    for r in range(n_rows):
        if rels_neg[r]:
            mat[r, 0] ^= np.uint64(1)
        for p_idx, cnt in rels_facs[r]:
            if cnt & 1:
                col = p_idx + 1
                mat[r, col >> 6] ^= np.uint64(1) << np.uint64(col & 63)

    deps_u64, n_deps = _gf2_solve_uint64(mat, n_cols)
    t_gf2 = time.perf_counter() - t_sieve_end
    for d_idx in range(n_deps):
        lhs = 1
        exps = [0] * n_fb
        for w in range(deps_u64.shape[1]):
            word = int(deps_u64[d_idx, w])
            while word:
                lsb = word & -word
                r_idx = (w << 6) + (lsb.bit_length() - 1)
                word ^= lsb
                lhs = (lhs * rels_x[r_idx]) % N
                for p_idx, cnt in rels_facs[r_idx]:
                    exps[p_idx] += cnt
        rhs = 1
        for p_idx, e in enumerate(exps):
            if e:
                rhs = (rhs * pow(fb[p_idx], e // 2, N)) % N
        for cand in (lhs - rhs, lhs + rhs):
            g = math.gcd(cand % N, N)
            if 1 < g < N:
                return g, (
                    f"Слой 3 (SIQS-12T v4 3-Gen+2LP+u64GF2, k={k}, B={B}, полин={polys_done}, "
                    f"отнош={len(rels_x)} [full={full_cnt}, 1LP={lp1_merged}, 2LP={lp2_merged}], "
                    f"sieve={t_sieve_end - t_start:.1f}s/gf2={t_gf2:.1f}s)"
                )
    return None, f"SIQS-12T v3: {n_deps} зависимостей GF(2) тривиальны"
