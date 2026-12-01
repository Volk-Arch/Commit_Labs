"""GPU-ускоренный (CuPy RawKernel / CUDA) и CPU statevector-движок поверх 10D ромб-DAG."""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np

from goldlab.quantum.crystal_dag import CrystalQubitChain
from goldlab.world.compute import device_info, resolve_backend


_RAW_CUDA_SRC = r"""
extern "C" __global__
void k1q_c64(float2* psi, long long half_n, long long stride,
             float2 u00, float2 u01, float2 u10, float2 u11) {
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= half_n) return;
    long long lo = i & (stride - 1);
    long long hi = i - lo;
    long long i0 = (hi << 1) + lo;
    long long i1 = i0 + stride;
    float2 a = psi[i0];
    float2 b = psi[i1];
    float2 r0 = make_float2(u00.x*a.x - u00.y*a.y + u01.x*b.x - u01.y*b.y,
                            u00.x*a.y + u00.y*a.x + u01.x*b.y + u01.y*b.x);
    float2 r1 = make_float2(u10.x*a.x - u10.y*a.y + u11.x*b.x - u11.y*b.y,
                            u10.x*a.y + u10.y*a.x + u11.x*b.y + u11.y*b.x);
    psi[i0] = r0;
    psi[i1] = r1;
}

extern "C" __global__
void kcp_c64(float2* psi, long long q4, int sh_lo, int sh_mid,
             long long mask_lo, long long mask_mid, float c, float s) {
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= q4) return;
    long long lo = i & mask_lo;
    long long rem = i >> sh_lo;
    long long mid = rem & mask_mid;
    long long top = rem >> sh_mid;
    long long idx = (((((top << 1) | 1LL) << sh_mid) | mid) << 1 | 1LL) << sh_lo | lo;
    float2 a = psi[idx];
    psi[idx] = make_float2(a.x * c - a.y * s, a.x * s + a.y * c);
}

extern "C" __global__
void kswap_c64(float2* psi, long long q4, int sh_lo, int sh_mid,
               long long mask_lo, long long mask_mid) {
    long long i = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (i >= q4) return;
    long long lo = i & mask_lo;
    long long rem = i >> sh_lo;
    long long mid = rem & mask_mid;
    long long top = rem >> sh_mid;
    long long i01 = (((((top << 1) | 0LL) << sh_mid) | mid) << 1 | 1LL) << sh_lo | lo;
    long long i10 = (((((top << 1) | 1LL) << sh_mid) | mid) << 1 | 0LL) << sh_lo | lo;
    float2 tmp = psi[i01];
    psi[i01] = psi[i10];
    psi[i10] = tmp;
}

extern "C" __global__
void kfill_comb_c64(float2* psi, long long n_pts, long long step, float amp) {
    long long k = (long long)blockDim.x * blockIdx.x + threadIdx.x;
    if (k >= n_pts) return;
    psi[k * step] = make_float2(amp, 0.0f);
}

extern "C" __global__
void kblock_max_c64(const float2* psi, long long n, long long chunk,
                    long long* out_idx, float* out_val, int n_blocks) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;
    long long start = (long long)b * chunk;
    long long end = start + chunk;
    if (end > n) end = n;
    long long best_i = start;
    float best_v = -1.0f;
    for (long long i = start; i < end; ++i) {
        float2 z = psi[i];
        float p = z.x * z.x + z.y * z.y;
        if (p > best_v) { best_v = p; best_i = i; }
    }
    out_idx[b] = best_i;
    out_val[b] = best_v;
}
"""

_CUDA_MOD = None


def _get_cuda_kernels():
    global _CUDA_MOD
    import cupy as cp
    if _CUDA_MOD is None:
        _CUDA_MOD = cp.RawModule(code=_RAW_CUDA_SRC)
    return (
        _CUDA_MOD.get_function("k1q_c64"),
        _CUDA_MOD.get_function("kcp_c64"),
        _CUDA_MOD.get_function("kswap_c64"),
        _CUDA_MOD.get_function("kfill_comb_c64"),
        _CUDA_MOD.get_function("kblock_max_c64"),
    )


def hardware_limits() -> Dict[str, object]:
    """Автоматически определяет железо (GPU VRAM / CPU RAM) и вычисляет лимиты кубитов и N."""
    info = device_info()
    active = resolve_backend(None, fast="gpu")
    vram_free = float(info["vram_free_gb"])
    ram_avail = float(info["ram_avail_gb"])

    gpu_budget_b = max(0.0, vram_free * 0.80) * (1024 ** 3)
    cpu_budget_b = max(0.0, ram_avail * 0.55) * (1024 ** 3)

    max_q_gpu = min(30, int(math.floor(math.log2(gpu_budget_b / 8.0)))) if gpu_budget_b >= 8 * 1024 else 0
    max_q_cpu = min(22, int(math.floor(math.log2(cpu_budget_b / 8.0)))) if cpu_budget_b >= 8 * 1024 else 16

    max_shor_cnt = max_q_gpu if (active == "gpu" and max_q_gpu >= 16) else min(19, max_q_cpu)
    max_shor_N = min(2_000_000_000, 1 << min(31, max_shor_cnt + 2))
    max_clifford = min(120_000, (int(math.sqrt(max(1024.0, ram_avail * 0.65 * (1024 ** 3)) / 0.5)) // 1000) * 1000)

    max_wave_modes = 128 if ram_avail >= 6.0 else 64
    return {
        "active_backend": active,
        "gpu_ok": bool(info["gpu_ok"]),
        "gpu_name": info["gpu_name"],
        "vram_total_gb": info["vram_total_gb"],
        "vram_free_gb": info["vram_free_gb"],
        "ram_total_gb": info["ram_total_gb"],
        "ram_avail_gb": info["ram_avail_gb"],
        "cpu_cores": info["cpu_cores"],
        "max_statevec_qubits_gpu": max_q_gpu,
        "max_statevec_qubits_cpu": max_q_cpu,
        "max_shor_counting_qubits": max_shor_cnt,
        "max_shor_N": max_shor_N,
        "max_clifford_qubits": max_clifford,
        "grover_max_qubits": min(24 if active == "gpu" else 16, max_shor_cnt),
        "max_wave_modes": max_wave_modes,
    }


def _apply_1q_cpu(psi, U, q: int, n: int):
    v = psi.reshape(1 << q, 2, 1 << (n - q - 1))
    a, b = v[:, 0, :], v[:, 1, :]
    na, nb = U[0, 0] * a + U[0, 1] * b, U[1, 0] * a + U[1, 1] * b
    v[:, 0, :], v[:, 1, :] = na, nb
    return psi


def _apply_cp_cpu(psi, c: int, t: int, phase_factor, n: int):
    hi, lo = (c, t) if c < t else (t, c)
    v = psi.reshape(1 << hi, 2, 1 << (lo - hi - 1), 2, 1 << (n - lo - 1))
    v[:, 1, :, 1, :] *= phase_factor
    return psi


def _apply_swap_cpu(psi, a: int, b: int, n: int):
    if a == b:
        return psi
    hi, lo = (a, b) if a < b else (b, a)
    v = psi.reshape(1 << hi, 2, 1 << (lo - hi - 1), 2, 1 << (n - lo - 1))
    tmp = v[:, 0, :, 1, :].copy()
    v[:, 0, :, 1, :] = v[:, 1, :, 0, :]
    v[:, 1, :, 0, :] = tmp
    return psi


def run_shor_iqft_fast(
    cell: CrystalQubitChain,
    t_cnt: int,
    N: int,
    a: int,
    use_gpu: bool | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str, int]:
    """Сквозной квантовый контур Шора (до t = 30 счётных кубитов = 8 ГБ VRAM на GPU без лишних копий)."""
    H_target = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=complex) / math.sqrt(2.0)
    H_10d, _, _, _ = cell.execute_unitary([H_target])

    want_gpu = (resolve_backend(None, fast="gpu") == "gpu") if use_gpu is None else bool(use_gpu)
    use_cuda = False
    if want_gpu and t_cnt >= 15:
        try:
            import cupy as cp
            use_cuda = True
        except Exception:
            use_cuda = False

    Q = 1 << t_cnt
    # Определяем шаг гребёнки ветви y=1 (a^x ≡ 1 mod N)
    val = a % N
    x = 1
    while val != 1 and x < Q:
        val = (val * a) % N
        x += 1
    step = x if val == 1 else Q
    n_pts = (Q + step - 1) // step
    amp_f = float(1.0 / math.sqrt(n_pts))

    if use_cuda:
        import cupy as cp
        k1q, kcp, kswap, kfill, kbmax = _get_cuda_kernels()
        psi = cp.zeros(Q, dtype=cp.complex64)
        tpb = 256
        kfill(((n_pts + tpb - 1) // tpb,), (tpb,), (psi, np.int64(n_pts), np.int64(step), np.float32(amp_f)))

        q4 = Q >> 2
        b4 = (q4 + tpb - 1) // tpb
        bh = ((Q >> 1) + tpb - 1) // tpb
        u00, u01 = np.complex64(H_10d[0, 0]), np.complex64(H_10d[0, 1])
        u10, u11 = np.complex64(H_10d[1, 0]), np.complex64(H_10d[1, 1])
        gates = t_cnt

        for q in range(t_cnt // 2):
            hi, lo = q, t_cnt - 1 - q
            sh_lo, sh_mid = t_cnt - lo - 1, lo - hi - 1
            kswap((b4,), (tpb,), (psi, np.int64(q4), np.int32(sh_lo), np.int32(sh_mid), np.int64((1 << sh_lo) - 1), np.int64((1 << sh_mid) - 1)))
            gates += 3
        for j in range(t_cnt - 1, -1, -1):
            for m in range(t_cnt - 1, j, -1):
                hi, lo = (j, m) if j < m else (m, j)
                sh_lo, sh_mid = t_cnt - lo - 1, lo - hi - 1
                ang = -math.pi / float(1 << (m - j))
                kcp((b4,), (tpb,), (psi, np.int64(q4), np.int32(sh_lo), np.int32(sh_mid), np.int64((1 << sh_lo) - 1), np.int64((1 << sh_mid) - 1), np.float32(math.cos(ang)), np.float32(math.sin(ang))))
                gates += 1
            stride = 1 << (t_cnt - j - 1)
            k1q((bh,), (tpb,), (psi, np.int64(Q >> 1), np.int64(stride), u00, u01, u10, u11))
            gates += 1

        # Zero-extra-VRAM поиск топ-пиков: делим Q на 4096 чанков и берём максимум каждого чанка (64 КБ VRAM!)
        n_blocks = min(4096, Q)
        chunk = (Q + n_blocks - 1) // n_blocks
        out_idx = cp.empty(n_blocks, dtype=cp.int64)
        out_val = cp.empty(n_blocks, dtype=cp.float32)
        kbmax(((n_blocks + tpb - 1) // tpb,), (tpb,), (psi, np.int64(Q), np.int64(chunk), out_idx, out_val, np.int32(n_blocks)))
        b_idx = cp.asnumpy(out_idx)
        b_val = cp.asnumpy(out_val).astype(np.float64)
        del psi, out_idx, out_val
        cp.get_default_memory_pool().free_all_blocks()

        ord_b = np.argsort(-b_val)[:32]
        return b_idx[ord_b], b_val[ord_b], np.empty(0, dtype=np.float64), "gpu", gates

    # CPU путь (NumPy)
    dtype = np.complex64 if t_cnt >= 16 else np.complex128
    psi = np.zeros(Q, dtype=dtype)
    psi[np.arange(0, Q, step, dtype=np.int64)] = dtype(amp_f)
    H_cpu = H_10d.astype(dtype)
    gates = t_cnt

    for q in range(t_cnt // 2):
        _apply_swap_cpu(psi, q, t_cnt - 1 - q, t_cnt)
        gates += 3
    for j in range(t_cnt - 1, -1, -1):
        for m in range(t_cnt - 1, j, -1):
            ang = -math.pi / float(1 << (m - j))
            _apply_cp_cpu(psi, m, j, dtype(np.exp(1j * ang)), t_cnt)
            gates += 1
        _apply_1q_cpu(psi, H_cpu, j, t_cnt)
        gates += 1

    probs = (psi.real * psi.real + psi.imag * psi.imag).astype(np.float64)
    if Q <= 64:
        top_idx = np.argsort(-probs)[:32]
        return top_idx.astype(np.int64), probs[top_idx], probs, "cpu", gates
    k_top = min(32, Q)
    idx_part = np.argpartition(probs, Q - k_top)[Q - k_top :]
    order = np.argsort(-probs[idx_part])
    top_idx = idx_part[order]
    return top_idx.astype(np.int64), probs[top_idx], np.empty(0, dtype=np.float64), "cpu", gates
