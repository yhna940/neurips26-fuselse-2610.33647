#!/usr/bin/env python3
"""End-to-end effect of FuseLSE (yhna/fuselse-kernel) inside an LLM training step and a
log-prob scoring pass, on a Llama-3.2-1B-shaped model (vocab 128,256, the vocab of the
paper's 512 x 128,256 shape).

The model is transformers' LlamaForCausalLM with Llama-3.2-1B's config, random init, bf16,
SDPA attention. Tokens are random: the logsumexp is a memory-bound reduction, so its time
depends on shapes, not values. Only the loss changes between arms:

  torch_ce      F.cross_entropy(logits.float(), y)            (what HF does by default)
  torch_lse     torch.logsumexp(logits.float()) - logit[y]     (the op FuseLSE replaces)
  fuselse       fuselse.logsumexp(logits.float()) - logit[y]   (the packaged kernel)
  compiled_ce   torch.compile(F.cross_entropy(logits.float(), y))
  liger_flce    Liger fused linear cross-entropy (never materializes logits; reference point)
  fuselse_ce_bf16  fuselse.cross_entropy on the bf16 logits (repository addition, when the
                build has it): single-pass forward, one-pass backward, fp32 math, no fp32 copy

Usage: python fuselse_e2e.py --out results/ [--quick]
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F


def load_fuselse():
    """FUSELSE_KERNEL_DIR: a local kernel folder holding build/ (e.g. a fresh kernel-builder
    build of the GitHub branch); otherwise the published package yhna/fuselse-kernel."""
    import os
    from kernels import get_local_kernel
    path = os.environ.get("FUSELSE_KERNEL_DIR")
    if not path:
        from huggingface_hub import snapshot_download
        path = snapshot_download("yhna/fuselse-kernel")
    return get_local_kernel(Path(path))


def build_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(  # meta-llama/Llama-3.2-1B config.json
        vocab_size=128256, hidden_size=2048, intermediate_size=8192, num_hidden_layers=16,
        num_attention_heads=32, num_key_value_heads=8, head_dim=64, max_position_embeddings=131072,
        rope_theta=500000.0, rope_scaling={"factor": 32.0, "high_freq_factor": 4.0, "low_freq_factor": 1.0,
                                            "original_max_position_embeddings": 8192, "rope_type": "llama3"},
        rms_norm_eps=1e-5, tie_word_embeddings=True, hidden_act="silu")
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).to("cuda", torch.bfloat16)
    return model


def make_losses(fuselse):
    def torch_ce(logits, y):
        return F.cross_entropy(logits.float(), y)

    def lse_loss(lse_fn):
        def f(logits, y):
            lf = logits.float()
            return (lse_fn(lf, dim=-1) - lf.gather(-1, y[:, None]).squeeze(-1)).mean()
        return f

    losses = {
        "torch_ce": torch_ce,
        "torch_lse": lse_loss(torch.logsumexp),
        "fuselse": lse_loss(fuselse.logsumexp),
        "compiled_ce": torch.compile(torch_ce),
    }
    if hasattr(fuselse, "cross_entropy"):  # repository addition: bf16 logits, no fp32 copy
        losses["fuselse_ce_bf16"] = lambda logits, y: fuselse.cross_entropy(logits, y)
    return losses


def try_liger():
    try:
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        return LigerFusedLinearCrossEntropyLoss()
    except Exception as e:  # noqa: BLE001
        print(f"liger unavailable: {e!r}", flush=True)
        return None


def cuda_time(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts), ts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    warm, iters = (2, 3) if args.quick else (5, 20)

    fuselse = load_fuselse()
    losses = make_losses(fuselse)
    liger = try_liger()
    model = build_model()
    V, d = model.config.vocab_size, model.config.hidden_size
    env = {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(), "cuda": torch.version.cuda}
    try:
        import transformers, kernels  # noqa: E401
        env["transformers"] = transformers.__version__; env["kernels"] = kernels.__version__
    except Exception:  # noqa: BLE001
        pass
    if liger is not None:
        import liger_kernel
        env["liger_kernel"] = getattr(liger_kernel, "__version__", "?")
    print(env, flush=True)
    results = {"env": env, "model": "Llama-3.2-1B config, random init, bf16, SDPA", "correctness": {},
               "train_step": [], "loss_only": [], "scoring": []}

    arms = list(losses) + (["liger_flce"] if liger is not None else [])

    def loss_for(arm, h, y):
        if arm == "liger_flce":
            return liger(model.lm_head.weight, h, y)
        return losses[arm](model.lm_head(h), y)

    # ---- correctness: one fwd+bwd per arm on the same weights/batch, no optimizer step
    torch.manual_seed(1)
    x = torch.randint(0, V, (2, 2048), device="cuda"); y = torch.randint(0, V, (2 * 2048,), device="cuda")
    ref = {}
    for arm in arms:
        model.zero_grad(set_to_none=True)
        h = model.model(input_ids=x).last_hidden_state.view(-1, d)
        loss = loss_for(arm, h, y); loss.backward()
        g_lm = model.lm_head.weight.grad.float().clone()
        g_q0 = model.model.layers[0].self_attn.q_proj.weight.grad.float().clone()
        if arm == "torch_ce":
            ref = {"loss": loss.item(), "g_lm": g_lm, "g_q0": g_q0}
        rel = lambda a, b: ((a - b).norm() / b.norm()).item()  # noqa: E731
        results["correctness"][arm] = {"loss": loss.item(), "loss_absdiff_vs_torch_ce": abs(loss.item() - ref["loss"]),
                                       "lm_head_grad_relL2_vs_torch_ce": rel(g_lm, ref["g_lm"]),
                                       "layer0_q_grad_relL2_vs_torch_ce": rel(g_q0, ref["g_q0"])}
        print("correctness", arm, results["correctness"][arm], flush=True)
    model.zero_grad(set_to_none=True)
    # raw kernel vs torch on real logits
    with torch.no_grad():
        lf = model.lm_head(model.model(input_ids=x).last_hidden_state.view(-1, d)).float()
        results["correctness"]["lse_maxabs_fuselse_vs_torch"] = (fuselse.logsumexp(lf, dim=-1) - torch.logsumexp(lf, dim=-1)).abs().max().item()
        del lf

    # ---- full training step: fwd + bwd + fused AdamW
    opt = torch.optim.AdamW(model.parameters(), lr=1e-6, fused=True)
    for seq, mb in ([(4096, 1), (4096, 4)] if not args.quick else [(4096, 1)]):
        N = seq * mb
        x = torch.randint(0, V, (mb, seq), device="cuda"); y = torch.randint(0, V, (N,), device="cuda")
        row = {"seq": seq, "micro_batch": mb, "tokens": N}
        for arm in arms:
            def step():
                h = model.model(input_ids=x).last_hidden_state.view(-1, d)
                loss_for(arm, h, y).backward()
                opt.step(); opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            try:
                med, ts = cuda_time(step, warm, iters)
                row[arm] = {"ms": med, "tok_per_s": N / med * 1e3, "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
            except torch.OutOfMemoryError:
                row[arm] = {"ms": None, "oom": True}
                opt.zero_grad(set_to_none=True)
            print("train", seq, mb, arm, row[arm], flush=True)
        results["train_step"].append(row)

        # loss block alone (logits given): fwd+bwd of the loss on [N, V] bf16 logits
        lrow = {"tokens": N}
        logits = torch.randn(N, V, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        for arm in losses:
            def lstep():
                losses[arm](logits, y).backward()
                logits.grad = None
            torch.cuda.empty_cache()
            med, _ = cuda_time(lstep, warm, iters)
            lrow[arm] = {"ms": med}
            print("loss_only", N, arm, med, flush=True)
        del logits
        results["loss_only"].append(lrow)

    # ---- scoring pass (no grad): per-token log-probs of given tokens, as for a GRPO/DPO
    # reference model. logp = logit[y] - lse(logits) in fp32.
    def score(lse_fn):
        def f(x, y):
            with torch.no_grad():
                lf = model.lm_head(model.model(input_ids=x).last_hidden_state).float()
                return lf.gather(-1, y[..., None]).squeeze(-1) - lse_fn(lf, dim=-1)
        return f
    def score_logsoftmax(x, y):
        with torch.no_grad():
            lf = model.lm_head(model.model(input_ids=x).last_hidden_state).float()
            return torch.log_softmax(lf, -1).gather(-1, y[..., None]).squeeze(-1)
    lp_compiled = torch.compile(lambda logits, y: logits.float().gather(-1, y[..., None]).squeeze(-1)
                                - torch.logsumexp(logits.float(), dim=-1))
    def score_compiled(x, y):
        with torch.no_grad():
            return lp_compiled(model.lm_head(model.model(input_ids=x).last_hidden_state), y)
    sarms = {"torch_lse": score(torch.logsumexp), "torch_log_softmax": score_logsoftmax,
             "fuselse": score(fuselse.logsumexp), "compiled": score_compiled}
    if hasattr(fuselse, "cross_entropy"):
        # log p(y) = -cross_entropy(reduction="none"), straight from the bf16 logits.
        def score_bf16(x, y):
            with torch.no_grad():
                logits = model.lm_head(model.model(input_ids=x).last_hidden_state)
                return -fuselse.cross_entropy(logits, y, reduction="none")
        sarms["fuselse_ce_bf16"] = score_bf16
    for seq, b in ([(4096, 4), (2048, 16)] if not args.quick else [(4096, 4)]):
        x = torch.randint(0, V, (b, seq), device="cuda"); y = torch.randint(0, V, (b, seq), device="cuda")
        row = {"seq": seq, "batch": b, "tokens": seq * b}
        refv = sarms["torch_lse"](x, y)
        for arm, fn in sarms.items():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            med, _ = cuda_time(lambda: fn(x, y), warm, iters)
            row[arm] = {"ms": med, "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                        "maxabs_vs_torch_lse": (fn(x, y) - refv).abs().max().item()}
            print("score", seq, b, arm, row[arm], flush=True)
        results["scoring"].append(row)

    (out / "fuselse_e2e.json").write_text(json.dumps(results, indent=2))
    print("wrote", out / "fuselse_e2e.json", flush=True)


if __name__ == "__main__":
    main()
