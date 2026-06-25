# Spike: Qwen3-MoE grouped-GEMM vs naive-loop micro-benchmark

**Date:** 2026-06-25
**Branch / worktree:** `worktree-qwen3-moe-grouped-gemm-spike`
**Status:** Design approved, pending implementation plan

## Problem

Unsloth's `FastQwen3MoeModel` patches the MoE block to a **naive per-expert Python
loop** (`Qwen3MoeSparseMoeBlock_fast_forward`, `unsloth/models/qwen3_moe.py:78`):
it iterates `for expert_idx in range(self.num_experts)`, gathering the tokens
routed to each expert and running that expert's MLP separately. For an A3B-class
model (e.g. `Qwen3-30B-A3B`, and the `Qwen-AgentWorld-35B-A3B` derivative, both
`model_type == "qwen3_moe"`) this means up to 128 small matmuls per layer.

Meanwhile a **fused grouped-GEMM** path already exists in the repo
(`unsloth/kernels/moe/grouped_gemm/`) with:
- a reference module `Qwen3MoeFusedGroupedGEMMBlock` with `from_hf()`
  (`grouped_gemm/reference/layers/qwen3_moe.py`),
- a passing correctness test (`unsloth/kernels/moe/tests/test_qwen3_moe.py`),
- parity/timing helpers in `unsloth/kernels/moe/tests/moe_utils.py`
  (`check_fwd`, `check_grads`, `run_forward`, `run_backward`).

It is **not** wired into the production `qwen3_moe.py` patching path. Wiring it in
is a medium-effort contribution — but before investing in the full PR (loader
integration, fallback path, test-suite coverage), we want to know the payoff.

## Goal

Produce **one decision-quality measurement**: how much faster (and how much less
peak memory) the grouped-GEMM MoE block is vs the naive loop, at the Qwen3-30B-A3B
architecture's dimensions, for **forward + backward** in bf16. Output a verdict:
is the speedup worth a real PR?

This is a **spike** — throwaway quality, no production wiring.

## Learning objective

The implementer (repo owner) wants to learn grouped-GEMM MoE by doing. Execution
is **step-by-step, implementer-driven**: for each step the guide explains the
concept and what to write; the implementer writes the code; the guide reviews
before advancing. By the end the implementer should understand: expert routing
(top-k), permute/unpermute (the token gather-scatter), the grouped-GEMM call, and
how the fused backward differs from the naive loop.

## Approach

A standalone benchmark script (run directly, not imported by the loader):

1. **Config.** Load dims via `AutoConfig.from_pretrained` on a mapped
   `Qwen3-30B-A3B` repo (representative stand-in). If the exact
   `Qwen-AgentWorld-35B-A3B` repo id is supplied, use its real config instead.
   Representative dims: hidden 2048, 128 experts, top-k 8, moe_intermediate 768.
2. **Build both blocks from the same weights.** Construct a stock HF
   `Qwen3MoeSparseMoeBlock` (naive path), then
   `Qwen3MoeFusedGroupedGEMMBlock.from_hf(block)` (fused path) so the comparison
   is apples-to-apples.
3. **Parity gate (run first).** Use `check_fwd` / `check_grads` to assert outputs
   and gradients match within tolerance. If parity fails, abort — a speed number
   off a wrong result is meaningless.
4. **Measure.** CUDA-event timing of forward, backward, and forward+backward, plus
   `torch.cuda.max_memory_allocated`, with warmup + N averaged iterations, for both
   paths. Random bf16 hidden states, fixed seed.
5. **Token-count sweep.** Repeat at a few token counts (e.g. 512 / 2048 / 8192),
   since grouped-GEMM's advantage grows with token count — this shows *where* it
   pays off, not a single point.
6. **Report.** Print a table (path x token-count -> fwd / bwd / total ms, peak MB,
   speedup ratio) and write a one-paragraph verdict back into this doc.

## Environment

- RTX 3090 (24 GB) — ample, since only the MoE block is benchmarked, not the full model.
- torch 2.12.0+cu130, triton 3.7.0, CUDA available (main checkout's `.venv312`).
- `grouped_gemm` is repo-local; importing requires `PYTHONPATH=unsloth/kernels/moe`
  (verified working). The script sets this explicitly; if the import fails it
  errors out — no silent fallback in a measurement script.

## Out of scope (deferred to the real PR if the spike wins)

- Loader / `from_pretrained` integration and patching `qwen3_moe.py`.
- Naive fallback path for when `grouped_gemm` is not installed.
- Full test-suite integration.
- `llama4` MoE and the Mamba selective-scan kernel (separate future efforts).

## Success criteria

- Parity check passes (fused matches naive within tolerance) — otherwise the spike
  reports "blocked: parity failure" with details.
- A reproducible table of fwd/bwd/total latency + peak memory for both paths across
  the token sweep.
- A written verdict: speedup magnitude, where it kicks in, and a
  recommend / don't-recommend on building the full PR.
- The implementer can explain routing, permute/unpermute, the grouped-GEMM call,
  and the fused backward.
