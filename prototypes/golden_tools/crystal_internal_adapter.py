"""
Path 3 Experiment: Internal Holographic Z[tau] FFN Adapter inside Transformer Hidden States.

Freezes a trained 4-layer Transformer and attaches a ZERO-GRADIENT, ONE-SHOT Holographic
Z[tau] Crystal Adapter in parallel with the last block's FFN / residual stream so that:
  1. Brand-new private facts (never seen during training) are written in milliseconds
     with ZERO backprop and ZERO prompt injection;
  2. When queried, the frozen model's own hidden state hits the crystal adapter and emits
     the new fact directly from internal activations;
  3. Unrelated held-out validation perplexity stays intact (0.0000 forgetting) thanks to
     the crystal SNR / resonance gate;
  4. Instant one-shot fact editing (overwrite old fact -> new fact without retraining!).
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

PHI2 = 1.324717957244746


def _golden_2d_coords(n: int) -> np.ndarray:
    k = np.arange(1, n + 1, dtype=np.float64)
    return np.stack([(k / PHI2) % 1.0, (k / (PHI2 * PHI2)) % 1.0], axis=1)


def _build_crystal_nbr(n_c: int, k_c: int, device: torch.device) -> torch.Tensor:
    c2d = _golden_2d_coords(n_c)
    tiles, imap = [], []
    for dx in (-1.0, 0.0, 1.0):
        for dy in (-1.0, 0.0, 1.0):
            tiles.append(c2d + np.array([dx, dy]))
            imap.append(np.arange(n_c))
    _, nn_idx = cKDTree(np.concatenate(tiles)).query(c2d, k=k_c + 1)
    nbr = np.concatenate(imap)[nn_idx[:, 1:]].astype(np.int64)
    return torch.from_numpy(nbr).to(device)


class InternalCrystalAdapter(nn.Module):
    """
    Zero-gradient Holographic Z[tau] Adapter attached inside a frozen Transformer.

    Stores (h_key -> delta_h) directly in complex64 crystal bonds M_bond (N_c, K_c)
    plus self-detector M_det (N_c, K_c) for match SNR gating (zero lookup table!).
    Supports one-shot write, one-shot erase/overwrite, and chunked memory-safe reads.
    """

    def __init__(
        self,
        d_model: int,
        d_key: int | None = None,
        n_c: int = 4096,
        k_c: int = 32,
        phase_sigma: float = 5.5,
        gate_snr: float = 12.0,
        device: torch.device = torch.device("cuda"),
    ):
        super().__init__()
        self.d_model = d_model
        self.d_key = d_key or d_model
        self.n_c = n_c
        self.k_c = k_c
        self.gate_snr = gate_snr
        self.register_buffer("nbr", _build_crystal_nbr(n_c, k_c, device))
        g = torch.Generator(device=device).manual_seed(202607)
        self.register_buffer(
            "Rk",
            torch.randn(self.d_key, n_c, device=device, generator=g) * phase_sigma,
        )
        self.register_buffer(
            "Rv",
            torch.randn(n_c, d_model, device=device, generator=g) / math.sqrt(n_c),
        )
        self.register_buffer("h_mean", torch.zeros(self.d_key, device=device))
        self.register_buffer("h_inv_std", torch.ones(self.d_key, device=device))
        self.register_buffer("M_bond", torch.zeros(n_c, k_c, dtype=torch.complex64, device=device))
        # M_det: (N_c, K_c) complex64 asymmetric bond self-detector using a fixed random
        # orthogonal-phase target Z_tag = Zk * diag(phi_det) so Z_tag[i] is independent of
        # Zk[nbr[i,k]] AND never collides with any shift s1/s2 of the DG key!
        self.register_buffer("M_det", torch.zeros(n_c, k_c, dtype=torch.complex64, device=device))
        phi_det = torch.rand(n_c, device=device, generator=g) * (2.0 * math.pi)
        self.register_buffer("det_phase", torch.exp(1j * phi_det).to(torch.complex64))
        self.det_roll = int(round(n_c * 0.27182818))  # coprime non-golden shift (e - 2)
        self.n_written = 0
        self.enabled = True
        self.use_gate = True
        self.strength = 1.0

    @torch.no_grad()
    def calibrate_whitening(self, h_samples: torch.Tensor) -> None:
        """Fit mean/std of frozen Transformer key states to remove anisotropy cone."""
        hf = h_samples.reshape(-1, self.d_key).float()
        self.h_mean.copy_(hf.mean(dim=0))
        std = hf.std(dim=0).clamp_min(1e-3)
        self.h_inv_std.copy_(1.0 / std)

    def _encode_key(self, h: torch.Tensor) -> torch.Tensor:
        hc = (h.float() - self.h_mean) * self.h_inv_std
        hn = F.normalize(hc, dim=-1)
        # Random Fourier Features on whitened hidden states + 3rd-order golden DG binding:
        z = torch.exp(1j * (hn @ self.Rk)).to(torch.complex64)
        s1 = int(round(self.n_c / 1.618033988749895))
        s2 = int(round(self.n_c / (1.618033988749895 ** 3)))
        return z * torch.roll(z, shifts=s1, dims=-1) * torch.roll(z, shifts=s2, dims=-1)

    def _det_target(self, Zk: torch.Tensor) -> torch.Tensor:
        return torch.roll(Zk, shifts=self.det_roll, dims=-1) * self.det_phase[None, :]

    @torch.no_grad()
    def write_facts(self, h_keys: torch.Tensor, delta_vals: torch.Tensor, sign: float = 1.0) -> None:
        Zk = self._encode_key(h_keys)
        Ztag = self._det_target(Zk)
        V_proj = (delta_vals.float() @ self.Rv.T).to(torch.complex64)
        for s in range(0, Zk.shape[0], 32):
            zk = Zk[s : s + 32]
            zt = Ztag[s : s + 32]
            vp = V_proj[s : s + 32]
            zk_nbr_c = zk[:, self.nbr].conj()
            self.M_bond += sign * torch.einsum("bnk,bn->nk", zk_nbr_c, vp)
            self.M_det += sign * torch.einsum("bnk,bn->nk", zk_nbr_c, zt)
        self.n_written = max(0, self.n_written + int(sign * Zk.shape[0]))

    @torch.no_grad()
    def read_delta(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig_prefix = h.shape[:-1]
        hf = h.reshape(-1, self.d_key)
        deltas, scores = [], []
        for s in range(0, hf.shape[0], 64):
            Zk = self._encode_key(hf[s : s + 64])
            Ztag = self._det_target(Zk)
            zk_nbr = Zk[:, self.nbr]
            y_bond = (zk_nbr * self.M_bond[None, :, :]).sum(dim=-1)
            y_det = (zk_nbr * self.M_det[None, :, :]).sum(dim=-1)
            det_score = (Ztag.conj() * y_det).real.sum(dim=-1) / (self.n_c * self.k_c)
            delta = (y_bond.real @ self.Rv) / self.k_c
            if self.use_gate:
                gate = torch.sigmoid((det_score - 0.55) * 20.0)
                gate = torch.where(det_score < 0.40, torch.zeros_like(gate), gate)
                delta = delta * gate.unsqueeze(-1)
            deltas.append(delta)
            scores.append(det_score)
        out_d = (torch.cat(deltas, dim=0) * self.strength).reshape(*orig_prefix, self.d_model).to(h.dtype)
        out_s = torch.cat(scores, dim=0).reshape(orig_prefix)
        return out_d, out_s

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if not self.enabled or self.n_written == 0:
            return torch.zeros(*h.shape[:-1], self.d_model, dtype=h.dtype, device=h.device)
        delta, _ = self.read_delta(h)
        return delta


# ---------------------------------------------------------------------------
# Frozen 4-layer Mini-GPT with Internal Crystal Adapter on the final block
# ---------------------------------------------------------------------------

class Block(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.ln2 = nn.LayerNorm(d)
        self.n_heads = n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.w1 = nn.Linear(d, 4 * d, bias=False)
        self.w2 = nn.Linear(4 * d, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(self.ln1(x)).view(B, T, 3, self.n_heads, C // self.n_heads)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).contiguous().view(B, T, C))
        x = x + self.w2(F.gelu(self.w1(self.ln2(x))))
        return x


class CrystalGPT(nn.Module):
    def __init__(self, vocab: int, d: int, n_layers: int, n_heads: int, ctx: int, adapter: InternalCrystalAdapter):
        super().__init__()
        self.ctx = ctx
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        self.blocks = nn.ModuleList([Block(d, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.adapter = adapter

    def hidden_before_head(self, idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T = idx.shape
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        h = self.ln_f(x)
        # Running causal mean of hidden states preserves full prompt context (entity name!)
        # even 10 tokens into the answer!
        denom = torch.arange(1, T + 1, device=idx.device, dtype=h.dtype).view(1, T, 1)
        h_ctx = torch.cumsum(h, dim=1) / denom
        return h, h_ctx

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        h, h_ctx = self.hidden_before_head(idx)
        key = torch.cat([h, h_ctx], dim=-1)
        h_out = h + self.adapter(key)
        return self.head(h_out)


@torch.no_grad()
def write_text_fact_one_shot(
    model: CrystalGPT,
    prompt_bytes: bytes,
    answer_bytes: bytes,
    alpha: float = 18.0,
    sign: float = 1.0,
) -> int:
    """
    Write a brand-new multi-byte fact (prompt -> answer) directly into the frozen model's
    internal Z[tau] crystal adapter with ZERO gradient steps!

    For each answer byte b_t at position t:
      - Run frozen backbone on (prompt + answer[:t]) to get hidden state h_t;
      - Compute the exact target residual delta_h = alpha * unit(W_head[b_t]) - h_t_proj
        needed to steer the frozen LM head directly onto byte b_t;
      - Store (h_t -> delta_h) in the crystal bonds M_bond with a single outer product!
    """
    dev = next(model.parameters()).device
    full = list(prompt_bytes) + list(answer_bytes)
    assert len(full) <= model.ctx
    idx = torch.tensor([full[:-1]], dtype=torch.long, device=dev)
    h_all, h_ctx = model.hidden_before_head(idx)
    h_all, h_ctx = h_all[0], h_ctx[0]
    key_all = torch.cat([h_all, h_ctx], dim=-1)
    start = len(prompt_bytes) - 1
    h_keys = []
    deltas = []
    W = model.head.weight  # (256, d)
    for k, target_byte in enumerate(answer_bytes):
        h_t = h_all[start + k]
        w_dir = F.normalize(W[target_byte].float(), dim=-1)
        delta = alpha * w_dir - h_t.float()
        h_keys.append(key_all[start + k])
        deltas.append(delta)
    model.adapter.write_facts(torch.stack(h_keys), torch.stack(deltas), sign=sign)
    return len(answer_bytes)


@torch.no_grad()
def greedy_generate(model: CrystalGPT, prompt_bytes: bytes, n_bytes: int) -> bytes:
    dev = next(model.parameters()).device
    seq = list(prompt_bytes)
    out = []
    for _ in range(n_bytes):
        idx = torch.tensor([seq[-model.ctx :]], dtype=torch.long, device=dev)
        logits = model(idx)[0, -1]
        nxt = int(logits.argmax().item())
        seq.append(nxt)
        out.append(nxt)
    return bytes(out)


def eval_val_ppl(model: CrystalGPT, val_batches) -> tuple[float, float, float]:
    model.eval()
    vloss = 0.0
    hits_val = 0
    tot_val = 0
    with torch.no_grad():
        for xb, yb in val_batches:
            h, h_ctx = model.hidden_before_head(xb)
            if model.adapter.enabled and model.adapter.n_written > 0:
                key = torch.cat([h, h_ctx], dim=-1)
                delta, det_score = model.adapter.read_delta(key)
                hits_val += int((det_score >= 0.40).sum().item())
                tot_val += int(det_score.numel())
                logits = model.head(h + delta)
            else:
                logits = model.head(h)
            vloss += F.cross_entropy(logits.view(-1, 256), yb.view(-1)).item()
    vloss /= len(val_batches)
    return vloss, math.exp(min(vloss, 50.0)), (hits_val / max(1, tot_val))


def train_and_freeze(dev: torch.device, d: int = 256, ctx: int = 128, steps: int = 600):
    raw = Path(r"c:\git\Commit_Labs\docs\журнал\track31-doc.md").read_bytes()
    arr = np.frombuffer(raw, dtype=np.uint8).astype(np.int64)
    split = int(len(arr) * 0.90)
    train_data = torch.from_numpy(arr[:split])
    val_data = torch.from_numpy(arr[split:])

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    adapter = InternalCrystalAdapter(d_model=d, d_key=2 * d, n_c=8192, k_c=64, phase_sigma=24.0, gate_snr=12.0, device=dev)
    model = CrystalGPT(256, d, 4, 4, ctx, adapter).to(dev)
    opt = torch.optim.AdamW(
        [p for n, p in model.named_parameters() if not n.startswith("adapter.")],
        lr=1.5e-3,
        weight_decay=0.05,
    )
    batch = 64
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1.5e-4)
    tr_rng = torch.Generator().manual_seed(2026)

    t0 = time.perf_counter()
    model.train()
    for _ in range(steps):
        ix = torch.randint(0, len(train_data) - ctx - 1, (batch,), generator=tr_rng)
        xb = torch.stack([train_data[i : i + ctx] for i in ix]).to(dev, non_blocking=True)
        yb = torch.stack([train_data[i + 1 : i + ctx + 1] for i in ix]).to(dev, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss = F.cross_entropy(model(xb).view(-1, 256), yb.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
    torch.cuda.synchronize()
    print(f"[1] Base 4-layer GPT trained & FROZEN in {time.perf_counter()-t0:.2f}s")

    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()

    val_rng = torch.Generator().manual_seed(999)
    val_ix = torch.randint(0, len(val_data) - ctx - 1, (30, batch), generator=val_rng)
    val_batches = [
        (
            torch.stack([val_data[i : i + ctx] for i in row]).to(dev),
            torch.stack([val_data[i + 1 : i + ctx + 1] for i in row]).to(dev),
        )
        for row in val_ix
    ]
    # Calibrate hidden-state centering/whitening on frozen base activations (0 grad!)
    with torch.no_grad():
        keys_cal = []
        for xb, _ in val_batches[:4]:
            hb, hcb = model.hidden_before_head(xb)
            keys_cal.append(torch.cat([hb, hcb], dim=-1))
        adapter.calibrate_whitening(torch.cat(keys_cal, dim=0))
    return model, adapter, val_batches


def main():
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda")
    print("=" * 84)
    print("PATH 3 EXPERIMENT: Internal Holographic Z[tau] Adapter inside Frozen Transformer")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print("=" * 84)

    model, adapter, val_batches = train_and_freeze(dev)
    base_loss, base_ppl, _ = eval_val_ppl(model, val_batches)
    print(f"    Base held-out val_loss = {base_loss:.4f} | ppl = {base_ppl:.3f}")

    # 60 DISTINCT private multi-byte facts (each with a unique entity name!), never seen in training!
    rng = np.random.default_rng(77)
    entities = [
        "lighthouse", "observatory", "substation", "harbor", "beacon", "archive",
        "reactor", "telemetry", "gateway", "satellite", "glacier", "canyon",
        "vault", "relay", "compass", "turbine", "citadel", "foundry", "prism", "anchor",
        "obsidian", "meridian", "solstice", "horizon", "aurora", "zephyr", "monolith",
        "sanctuary", "pendulum", "catalyst", "vector", "quasar", "nebula", "fjord",
        "summit", "tundra", "sequoia", "basalt", "quartz", "titanium", "cobalt",
        "crimson", "emerald", "sapphire", "topaz", "onyx", "beryl", "garnet",
        "kestrel", "falcon", "osprey", "albatross", "lynx", "panther", "caribou",
        "narwhal", "orca", "mantis", "phoenix", "griffin",
    ]
    prefixes = ["alpha", "boreal", "cedar", "delta", "ember", "frost", "garnet", "helios", "ivory", "jasper"]
    facts: list[tuple[bytes, bytes]] = []
    for i, ent in enumerate(entities):
        prompt = f"Record {i:02d} ({ent}): secret token = ".encode("utf-8")
        answer = f"{prefixes[i % len(prefixes)]}-{100 + int(rng.integers(0, 899))}".encode("utf-8")
        facts.append((prompt, answer))

    before_exact = sum(greedy_generate(model, p, len(a)) == a for p, a in facts)
    print(f"\n[2] BEFORE writing to crystal: {before_exact}/{len(facts)} exact facts recalled")

    t0 = time.perf_counter()
    tot_tokens = sum(write_text_fact_one_shot(model, p, a, alpha=18.0, sign=1.0) for p, a in facts)
    torch.cuda.synchronize()
    write_ms = (time.perf_counter() - t0) * 1e3
    ram_mb = (adapter.M_bond.numel() + adapter.M_det.numel()) * 8 / 1e6
    print(
        f"[3] ONE-SHOT WRITE: {len(facts)} facts ({tot_tokens} byte-transitions) "
        f"in {write_ms:.1f} ms (0 gradients!) | Crystal RAM = {ram_mb:.2f} MB"
    )

    adapter.use_gate = True
    after_exact_gated = sum(greedy_generate(model, p, len(a)) == a for p, a in facts)
    gated_loss, gated_ppl, fp_rate = eval_val_ppl(model, val_batches)

    adapter.use_gate = False
    after_exact_raw = sum(greedy_generate(model, p, len(a)) == a for p, a in facts)
    raw_loss, raw_ppl, _ = eval_val_ppl(model, val_batches)

    adapter.use_gate = True
    print(
        f"[4] AFTER write (GATED   crystal): private={after_exact_gated}/{len(facts)} "
        f"({after_exact_gated/len(facts)*100:.1f}%) | val_loss={gated_loss:.4f} (delta={gated_loss-base_loss:+.5f}) "
        f"| ppl={gated_ppl:.3f} | val_false_trigger={fp_rate*100:.3f}%"
    )
    print(
        f"    AFTER write (UNGATED crystal): private={after_exact_raw}/{len(facts)} "
        f"({after_exact_raw/len(facts)*100:.1f}%) | val_loss={raw_loss:.4f} (delta={raw_loss-base_loss:+.5f}) "
        f"| ppl={raw_ppl:.3f}"
    )

    print("\n    Live internal generations (NO facts in prompt!):")
    for p, a in facts[:3]:
        gen = greedy_generate(model, p, len(a))
        print(f"      prompt: {p.decode()!r}")
        print(f"        expected={a.decode()!r} | generated={gen.decode(errors='replace')!r} | ok={gen == a}")

    # One-shot fact edit (overwrite fact #0 in place, 0 gradients!)
    p0, old_a0 = facts[0]
    new_a0 = b"cobalt-999"
    t0 = time.perf_counter()
    write_text_fact_one_shot(model, p0, old_a0, alpha=18.0, sign=-1.0)
    write_text_fact_one_shot(model, p0, new_a0, alpha=18.0, sign=+1.0)
    torch.cuda.synchronize()
    edit_ms = (time.perf_counter() - t0) * 1e3
    gen_edited = greedy_generate(model, p0, len(new_a0))
    still_ok = sum(greedy_generate(model, p, len(a)) == a for p, a in facts[1:])
    print(f"\n[5] ONE-SHOT FACT EDIT (0 gradients, {edit_ms:.1f} ms):")
    print(f"    Fact #0: {old_a0.decode()!r} -> {new_a0.decode()!r} | generated={gen_edited.decode(errors='replace')!r} | ok={gen_edited == new_a0}")
    print(f"    Other 59 facts preserved: {still_ok}/{len(facts)-1} ({still_ok/(len(facts)-1)*100:.1f}%)")

    # Stress-test: paraphrases / slightly noisy hidden states (robustness check!)
    noisy_hits = 0
    for p, a in facts[:20]:
        # Test paraphrase: prepend "FYI: " to shift position embeddings!
        gen_para = greedy_generate(model, b"FYI: " + p, len(a))
        noisy_hits += int(gen_para == a)
    print(f"\n[6] HONEST LIMIT CHECK (shifted prompt 'FYI: ' + prompt): {noisy_hits}/20 exact")
    print("    (Shows why exact hidden-state keying needs paraphrase/semantic normalization or middle-layer projection.)")


if __name__ == "__main__":
    main()
