"""
Crystal FFN Benchmark (Path 2): Can a Golden Quasicrystal Z[tau] layer replace
dense Transformer FFN layers at 4x parameter compression?

Two CUDA experiments on RTX 5060 Ti:
  A) Real Language Modeling (4-layer Mini-GPT on track31-doc.md, 4.6 MB, byte-level)
     comparing 8 FFN architectures at identical 25% compressed budget vs 100% dense FFN.
  B) Pure Associative Key->Value Fact Memory (Geva et al. 2021 view of FFN) +
     zero-gradient One-Shot Holographic Z[tau] Crystal of the exact same byte budget.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.spatial import cKDTree

TAU = (1.0 + math.sqrt(5.0)) / 2.0
PHI2 = 1.324717957244746


def _golden_2d_coords(n: int) -> np.ndarray:
    k = np.arange(1, n + 1, dtype=np.float64)
    a1 = 1.0 / PHI2
    a2 = 1.0 / (PHI2 * PHI2)
    return np.stack([(k * a1) % 1.0, (k * a2) % 1.0], axis=1)


def make_random_mask(h: int, d: int, k: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    mask = np.zeros((h, d), dtype=np.float32)
    for i in range(h):
        mask[i, rng.choice(d, size=k, replace=False)] = 1.0
    return torch.from_numpy(mask)


def make_golden_local_mask(h: int, d: int, k: int, shift: float = 0.0) -> torch.Tensor:
    c_in = _golden_2d_coords(d)
    c_hid = (_golden_2d_coords(h) + shift) % 1.0
    tiles, idx_map = [], []
    for dx in (-1.0, 0.0, 1.0):
        for dy in (-1.0, 0.0, 1.0):
            tiles.append(c_in + np.array([dx, dy]))
            idx_map.append(np.arange(d))
    _, nn_idx = cKDTree(np.concatenate(tiles)).query(c_hid, k=k)
    cols = np.concatenate(idx_map)[nn_idx]
    mask = np.zeros((h, d), dtype=np.float32)
    mask[np.arange(h)[:, None], cols] = 1.0
    return torch.from_numpy(mask)


def make_golden_expander_mask(h: int, d: int, k: int, seed_phase: float = 0.0) -> torch.Tensor:
    mask = np.zeros((h, d), dtype=np.float32)
    stride1 = int(round(d / TAU)) | 1
    stride2 = int(round(d / (TAU * TAU))) | 1
    offset0 = int(round(seed_phase * d))
    for i in range(h):
        base = (offset0 + i * stride1) % d
        picked: set[int] = set()
        t = 0
        while len(picked) < k:
            j = (base + int(round(t * d / TAU)) + (t // 2) * stride2) % d
            picked.add(j)
            t += 1
        mask[i, list(picked)] = 1.0
    return torch.from_numpy(mask)


class DenseFullFFN(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.w1 = nn.Linear(d, 4 * d, bias=False)
        self.w2 = nn.Linear(4 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.gelu(self.w1(x)))


class DenseNarrowFFN(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.w1 = nn.Linear(d, d, bias=False)
        self.w2 = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.gelu(self.w1(x)))


class LowRankFFN(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        h = 4 * d
        r = max(1, (2 * d * d) // (2 * (d + h)))
        self.v1 = nn.Linear(d, r, bias=False)
        self.u1 = nn.Linear(r, h, bias=False)
        self.v2 = nn.Linear(h, r, bias=False)
        self.u2 = nn.Linear(r, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.u2(self.v2(F.gelu(self.u1(self.v1(x)))))


class FFTSpectralFFN(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.w1_a = nn.Linear(d // 2, d, bias=False)
        self.w1_b = nn.Linear(d // 2, d, bias=False)
        self.w2_a = nn.Linear(d, d // 2, bias=False)
        self.w2_b = nn.Linear(d, d // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = torch.fft.fft(x.float(), dim=-1, norm="ortho")
        xr, xi = xf.real.to(orig_dtype), xf.imag.to(orig_dtype)
        d2 = x.shape[-1] // 2
        h1 = torch.cat([
            self.w1_a(xr[..., :d2] + xi[..., d2:]),
            self.w1_b(xr[..., d2:] - xi[..., :d2]),
        ], dim=-1)
        h1 = F.gelu(h1)
        hf = torch.fft.ifft(h1.float(), dim=-1, norm="ortho")
        hr, hi = hf.real.to(orig_dtype), hf.imag.to(orig_dtype)
        return torch.cat([
            self.w2_a(hr[..., :x.shape[-1]]),
            self.w2_b(hr[..., x.shape[-1]:] + hi[..., :x.shape[-1]]),
        ], dim=-1)


class MaskedSparseFFN(nn.Module):
    def __init__(self, d: int, mask1: torch.Tensor, mask2: torch.Tensor):
        super().__init__()
        h = 4 * d
        self.register_buffer("m1", mask1)
        self.register_buffer("m2", mask2)
        fan1 = float(mask1.sum(dim=1).mean().item())
        fan2 = float(mask2.sum(dim=1).mean().item())
        self.w1 = nn.Parameter(torch.randn(h, d) * math.sqrt(2.0 / fan1) * mask1)
        self.w2 = nn.Parameter(torch.randn(d, h) * math.sqrt(1.0 / fan2) * mask2)
        self.active_params = int(mask1.sum().item() + mask2.sum().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.gelu(F.linear(x, self.w1 * self.m1)), self.w2 * self.m2)


class GoldenWaveSpreadFFN(nn.Module):
    def __init__(self, d: int, mask1: torch.Tensor, mask2: torch.Tensor, hop_deg: int = 8):
        super().__init__()
        h = 4 * d
        self.register_buffer("m1", mask1)
        self.register_buffer("m2", mask2)
        fan1 = float(mask1.sum(dim=1).mean().item())
        fan2 = float(mask2.sum(dim=1).mean().item())
        self.w1 = nn.Parameter(torch.randn(h, d) * math.sqrt(2.0 / fan1) * mask1)
        self.w2 = nn.Parameter(torch.randn(d, h) * math.sqrt(1.0 / fan2) * mask2)
        c = _golden_2d_coords(h)
        tiles, imap = [], []
        for dx in (-1.0, 0.0, 1.0):
            for dy in (-1.0, 0.0, 1.0):
                tiles.append(c + np.array([dx, dy]))
                imap.append(np.arange(h))
        dists, nn_idx = cKDTree(np.concatenate(tiles)).query(c, k=hop_deg + 1)
        nbr = np.concatenate(imap)[nn_idx[:, 1:]]
        w = np.exp(-dists[:, 1:] / (np.median(dists[:, 1:]) + 1e-9)).astype(np.float32)
        w /= (w.sum(axis=1, keepdims=True) + 1e-9)
        self.register_buffer("hop_nbr", torch.from_numpy(nbr.astype(np.int64)))
        self.register_buffer("hop_w", torch.from_numpy(w))
        self.mix = nn.Parameter(torch.tensor(0.15))
        self.active_params = int(mask1.sum().item() + mask2.sum().item()) + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(F.linear(x, self.w1 * self.m1))
        h_diff = (h[..., self.hop_nbr] * self.hop_w).sum(dim=-1)
        h = h + self.mix * (h_diff - h)
        return F.linear(h, self.w2 * self.m2)


class Block(nn.Module):
    def __init__(self, d: int, n_heads: int, ffn: nn.Module):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.n_heads = n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ffn = ffn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, C // self.n_heads)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        a = a.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.proj(a)
        x = x + self.ffn(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, n_heads: int, ctx: int, ffn_fn):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, n_heads, ffn_fn(l)) for l in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def count_ffn_params(model: MiniGPT) -> int:
    return sum(
        b.ffn.active_params if hasattr(b.ffn, "active_params") else sum(p.numel() for p in b.ffn.parameters())
        for b in model.blocks
    )


def load_corpus_bytes() -> tuple[torch.Tensor, torch.Tensor]:
    path = Path(r"c:\git\Commit_Labs\docs\журнал\track31-doc.md")
    arr = np.frombuffer(path.read_bytes(), dtype=np.uint8).astype(np.int64)
    split = int(len(arr) * 0.90)
    return torch.from_numpy(arr[:split]), torch.from_numpy(arr[split:])


def run_lm_experiment(device: torch.device, steps: int = 800, batch: int = 64, ctx: int = 128):
    print("=" * 84)
    print("EXPERIMENT A: 4-layer Mini-GPT (d=256, byte-level on track31-doc.md 4.6 MB)")
    print(f"Device: {torch.cuda.get_device_name(0)} | steps={steps}, batch={batch}, ctx={ctx}")
    print("=" * 84)

    train_data, val_data = load_corpus_bytes()
    d, n_layers, n_heads = 256, 4, 4
    h, k = 4 * d, 64

    builders = {
        "Dense_Full (100%)": lambda l: DenseFullFFN(d),
        "Dense_Narrow (25%)": lambda l: DenseNarrowFFN(d),
        "LowRank_4d (25%)": lambda l: LowRankFFN(d),
        "FFT_Spectral (25%)": lambda l: FFTSpectralFFN(d),
        "Random_Sparse_4d (25%)": lambda l: MaskedSparseFFN(
            d,
            make_random_mask(h, d, k, seed=100 + l * 2),
            make_random_mask(d, h, 4 * k, seed=101 + l * 2),
        ),
        "Golden_Local_4d (25%)": lambda l: MaskedSparseFFN(
            d,
            make_golden_local_mask(h, d, k, shift=0.17 * l),
            make_golden_local_mask(d, h, 4 * k, shift=0.31 * l),
        ),
        "Golden_Expander_4d (25%)": lambda l: MaskedSparseFFN(
            d,
            make_golden_expander_mask(h, d, k, seed_phase=0.13 * l),
            make_golden_expander_mask(d, h, 4 * k, seed_phase=0.29 * l),
        ),
        "Golden_WaveSpread_4d (25%)": lambda l: GoldenWaveSpreadFFN(
            d,
            make_golden_expander_mask(h, d, k, seed_phase=0.13 * l),
            make_golden_expander_mask(d, h, 4 * k, seed_phase=0.29 * l),
        ),
    }

    val_rng = torch.Generator().manual_seed(999)
    val_ix = torch.randint(0, len(val_data) - ctx - 1, (40, batch), generator=val_rng)
    val_batches = [
        (
            torch.stack([val_data[i : i + ctx] for i in row]).to(device),
            torch.stack([val_data[i + 1 : i + ctx + 1] for i in row]).to(device),
        )
        for row in val_ix
    ]

    for name, fn in builders.items():
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        model = MiniGPT(256, d, n_layers, n_heads, ctx, fn).to(device)
        ffn_p = count_ffn_params(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=0.05)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)

        tr_rng = torch.Generator().manual_seed(2026)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        model.train()
        for _ in range(steps):
            ix = torch.randint(0, len(train_data) - ctx - 1, (batch,), generator=tr_rng)
            xb = torch.stack([train_data[i : i + ctx] for i in ix]).to(device, non_blocking=True)
            yb = torch.stack([train_data[i + 1 : i + ctx + 1] for i in ix]).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = F.cross_entropy(logits.view(-1, 256), yb.view(-1))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        model.eval()
        vloss = 0.0
        with torch.no_grad():
            for xb, yb in val_batches:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    vloss += F.cross_entropy(model(xb).view(-1, 256), yb.view(-1)).item()
        vloss /= len(val_batches)
        bpb = vloss / math.log(2.0)
        ppl = math.exp(vloss)
        print(
            f"{name:28s} | FFN={ffn_p:9,d} | val_loss={vloss:.4f} | "
            f"bpb={bpb:.4f} | ppl={ppl:6.3f} | time={dt:5.2f}s"
        )


def run_kv_experiment(device: torch.device, n_facts: int = 1024, d: int = 256, epochs: int = 250):
    print("\n" + "=" * 84)
    print(f"EXPERIMENT B: Pure FFN Key->Value Fact Memory ({n_facts} random facts in R^{d})")
    print("=" * 84)

    torch.manual_seed(7)
    keys = F.normalize(torch.randn(n_facts, d, device=device), dim=-1)
    vals = F.normalize(torch.randn(n_facts, d, device=device), dim=-1)
    h, k = 4 * d, 64

    layers = {
        "Dense_Full (100%)": DenseFullFFN(d),
        "Dense_Narrow (25%)": DenseNarrowFFN(d),
        "LowRank_4d (25%)": LowRankFFN(d),
        "FFT_Spectral (25%)": FFTSpectralFFN(d),
        "Random_Sparse_4d (25%)": MaskedSparseFFN(
            d, make_random_mask(h, d, k, seed=70), make_random_mask(d, h, 4 * k, seed=71)
        ),
        "Golden_Local_4d (25%)": MaskedSparseFFN(
            d, make_golden_local_mask(h, d, k, shift=0.0), make_golden_local_mask(d, h, 4 * k, shift=0.2)
        ),
        "Golden_Expander_4d (25%)": MaskedSparseFFN(
            d, make_golden_expander_mask(h, d, k, seed_phase=0.0), make_golden_expander_mask(d, h, 4 * k, seed_phase=0.2)
        ),
        "Golden_WaveSpread_4d (25%)": GoldenWaveSpreadFFN(
            d, make_golden_expander_mask(h, d, k, seed_phase=0.0), make_golden_expander_mask(d, h, 4 * k, seed_phase=0.2)
        ),
    }

    for name, layer in layers.items():
        torch.manual_seed(42)
        layer = layer.to(device)
        pcount = layer.active_params if hasattr(layer, "active_params") else sum(p.numel() for p in layer.parameters())
        opt = torch.optim.AdamW(layer.parameters(), lr=8e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-4)
        t0 = time.perf_counter()
        for _ in range(epochs):
            loss = F.mse_loss(layer(keys), vals)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        with torch.no_grad():
            pred = F.normalize(layer(keys), dim=-1)
            sim = pred @ vals.T
            top1 = (sim.argmax(dim=-1) == torch.arange(n_facts, device=device)).float().mean().item()
            cos_diag = sim.diagonal().mean().item()
        print(
            f"{name:28s} | params={pcount:7,d} | cos={cos_diag:.4f} | "
            f"top1={top1*100:6.2f}% | train_t={dt:4.2f}s"
        )

    # One-shot Linear Hebb (0 gradients, 65,536 float32 = 12.5% budget)
    t0 = time.perf_counter()
    W_hebb = vals.T @ keys
    pred_h = F.normalize(keys @ W_hebb.T, dim=-1)
    sim_h = pred_h @ vals.T
    top1_h = (sim_h.argmax(dim=-1) == torch.arange(n_facts, device=device)).float().mean().item()
    cos_h = sim_h.diagonal().mean().item()
    dt_h = time.perf_counter() - t0
    print(
        f"{'OneShot_LinearHebb (12.5%)':28s} | params={d*d:7,d} | cos={cos_h:.4f} | "
        f"top1={top1_h*100:6.2f}% | write_t={dt_h*1e3:4.2f}ms (0 grad)"
    )

    # One-shot Z[tau] Holographic Crystal (0 gradients!) across 3 crystal sizes:
    # (2048x32 = 131K f32 eq [25%], 4096x64 = 524K f32 eq [100%], 8192x64 = 1M f32 eq [200%])
    for tag, N_c, K_c in [
        ("OneShot_Ztau (25% eq)", 2048, 32),
        ("OneShot_Ztau (100% eq)", 4096, 64),
        ("OneShot_Ztau (200% eq)", 8192, 64),
    ]:
        t0 = time.perf_counter()
        c2d = _golden_2d_coords(N_c)
        tiles, imap = [], []
        for dx in (-1.0, 0.0, 1.0):
            for dy in (-1.0, 0.0, 1.0):
                tiles.append(c2d + np.array([dx, dy]))
                imap.append(np.arange(N_c))
        _, nn_idx = cKDTree(np.concatenate(tiles)).query(c2d, k=K_c + 1)
        nbr = torch.from_numpy(np.concatenate(imap)[nn_idx[:, 1:]].astype(np.int64)).to(device)
        g_rng = torch.Generator(device=device).manual_seed(123)
        Rk = torch.randn(d, N_c, device=device, generator=g_rng) * math.pi
        Rv = torch.randn(d, N_c, device=device, generator=g_rng) * math.pi
        Zk = torch.exp(1j * (keys @ Rk)).to(torch.complex64)
        Zv = torch.exp(1j * (vals @ Rv)).to(torch.complex64)
        M = torch.zeros(N_c, K_c, dtype=torch.complex64, device=device)
        for s in range(0, n_facts, 64):
            M += torch.einsum("bnk,bn->nk", Zk[s : s + 64][:, nbr].conj(), Zv[s : s + 64])
        preds_z = [(Zk[s : s + 64][:, nbr] * M[None, :, :]).sum(dim=-1) for s in range(0, n_facts, 64)]
        Yz = torch.cat(preds_z, dim=0)
        sim_z = (Yz.conj() @ Zv.T).real
        top1_z = (sim_z.argmax(dim=-1) == torch.arange(n_facts, device=device)).float().mean().item()
        cos_z = (F.normalize(Yz.real, dim=-1) * F.normalize(Zv.real, dim=-1)).sum(-1).mean().item()
        torch.cuda.synchronize()
        dt_z = time.perf_counter() - t0
        print(
            f"{tag:28s} | params={N_c*K_c*2:7,d} | cos={cos_z:.4f} | "
            f"top1={top1_z*100:6.2f}% | write_t={dt_z*1e3:5.1f}ms (0 grad)"
        )


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA required for this benchmark"
    dev = torch.device("cuda")
    run_lm_experiment(dev, steps=800, batch=64, ctx=128)
    run_kv_experiment(dev, n_facts=1024, d=256, epochs=250)
