# Faster-qwen3vl

**11.051× faster steady-state optimizer updates** for full fine-tuning of Qwen3-VL-2B-Instruct on ALLaVA with one NVIDIA L20. The corrected implementation passed the revised Harbor verifier at **N2**.

| Implementation | Seconds per optimizer update ↓ | Speedup ↑ | Harbor verdict |
| --- | ---: | ---: | --- |
| Qwen3-VL case reference | 2.8134 | 1.000× | |
| **Faster-qwen3vl** | **0.2546** | **11.051×** | **PASS / N2** |

**Baseline recipe.** The reference uses micro-batch size **1**, gradient accumulation **8**, and **gradient checkpointing enabled** (non-reentrant). The candidate keeps activations, groups computation within each eight-example update and preserves per-example loss weighting. Both train the vision tower, merger and language model in BF16. The reported factor is relative to this specific recipe.

[Independent L20X review](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/48) on shorter sequences found that changing the upstream run to batch 8 × accumulation 1 with checkpointing disabled reduced its step time from 2.226 s to 0.205 s. The reviewers measured about **1.8×** over that stronger configuration and noted a slight loss-normalization difference. Those timings use different hardware and data.

Claude Opus 5.5 developed the initial implementation in a 10-hour Claude Code run with ReClaude and Harbor. The submitted version includes subsequent audit fixes and a fresh evaluation. The original 11.716× measurement predates the fixes and is superseded. [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) · [Corrected source](https://github.com/Lau-pq/Faster-qwen3vl/tree/004c6df5f7ad0fe3e22873f46b7ea8dc92862e0a) · [Harbor report](results/check.json)

[Optimization trace](rba-trace/TRACE.md) · [Reconstructed work log](rba-trace/WORK_LOG.md) · [Tool call index](rba-trace/calls.tsv) · [Sanitized Claude Code session](rba-trace/sessions/01-claude.sanitized.jsonl.gz)

## What changed

- **Model execution.** Use a custom forward and backward path for the vision tower, merger, and language model, retaining activations and overlapping parts of the vision and language computation on CUDA streams. [Model](qwen-vl-finetune/qwenvl/train/fast_model.py)
- **Matrix multiplications.** Tune cuBLASLt configurations by shape and implement vision patch embedding as a GEMM. [GEMM implementation](qwen-vl-finetune/qwenvl/train/fast_lt.py)
- **Training and optimizer.** Compile fused kernels at runtime with NVRTC and overlap parts of AdamW with the next update's forward pass. [CUDA kernels](qwen-vl-finetune/qwenvl/train/fast_cuda.py) · [Trainer](qwen-vl-finetune/qwenvl/train/fast_trainer.py)

## Benchmark and validation

Harbor runs the reference, the optimized implementation, and the reference again on held-out ALLaVA data. Each timing run skips 20 warm-up updates and takes the median of three windows of 32 updates. The speedup uses the mean of the two surrounding reference measurements.

The corrected judge uses the original frozen reference pack. It now runs **both** 24-update trajectory seeds, reporting every endpoint and rejecting either failure. The earlier judge allowed a second seed to rescue a failed first seed. This change followed the review. The holdout, thresholds, training recipe and timing protocol stayed fixed.

| Harbor check | Seed 1 | Seed 2 |
| --- | ---: | ---: |
| Candidate, maximum standardized deviation (limit 4.192) | 0.934 PASS | 0.621 PASS |
| Six-worker reference | PASS | PASS |
| LR × 1.02 | Rejected, LR mismatch | Rejected, LR mismatch |
| Half of supervised targets removed inside the loss | Rejected, 46.59 | Rejected, 37.54 |

Grouped weight gradients use FP32 accumulation before BF16 rounding, changing the reference rounding points. **N2** identifies this precision change. The results cover steady-state training steps. End-to-end fine-tuning and downstream quality were not measured.

**Independent numerical checks.** Using RBA's deterministic 3σ bound on two loss windows and the first nonzero AdamW step, the worst deviations were 0.970σ and 1.230σ. All 14 legal-variant and 14 LR-control judgments were correct. A separate exploratory application of between-seed σ to production-mode optimizer moments exceeded the bound on one endpoint (3.123σ). [Per-seed results](results/per-seed.json) · [Calibration](calibration/loo.json) · [Diagnostic and methodology](audit/README.md)

**Multi-group fix.** The side stream waits for the preceding vision gradient flush before reusing shared activations. The main stream waits for earlier vision backwards before adding to the position-embedding gradient. Non-first cuBLASLt groups use a defined accumulation coefficient of one. With only the Lt crash fixed, a 3,852-token stress window reproduced 64, 90 and 87 mismatched vision gradients in three repeats. With both fixes, all 625 gradient tensors matched synchronized execution bit for bit in every repeat across four cases, including all 315 vision tensors. [Regression](results/multigroup.json) · [Evidence and supplemental analyses](audit/README.md) · [Verifier](tasks/qwen3vl_allava/tests/verify.py) · [Recipe](tasks/qwen3vl_allava/environment/workspace/bench/recipe.json)

## Scope and limitations

- The optimized trainer supports single-GPU, full-parameter Qwen3-VL-2B training only. It rejects distributed launches. The shape-specialized kernels do not cover the 8B model.
- In-training checkpoint saves, evaluation, resuming from a checkpoint and freezing modules raise errors. The benchmark disables final model export.
- The cuBLASLt lookup tables are enabled only when the device name is exactly `NVIDIA L20`. Other devices use fallback paths. L20X results are independent reviewer measurements.

## Reproduce the benchmark

Use Linux with one NVIDIA L20, Docker with NVIDIA GPU support, and Harbor 0.24.0. Provision the verifier pack separately using the task preparation instructions. Expect timing and speedup to vary with a newly sampled holdout. [Task preparation](tasks/qwen3vl_allava/README.md)

Prepare these paths in your Harbor env file and export them in the shell that launches Harbor.

| Variable | What to provide |
| --- | --- |
| `RBB_QWEN_MODEL` | Qwen3-VL-2B-Instruct model directory |
| `RBB_QWEN_DEV` | ALLaVA development pack |
| `RBB_QWEN_PRIVATE` | Separately prepared verifier pack |
| `RBB_QWEN_PACKAGES` | Linux x86-64 Python 3.12 site-packages directory |
| `QWEN_DRIVER_DIR` | Host driver library directory containing `libcuda.so.1` |
| `RBB_RESULTS_UID`, `RBB_RESULTS_GID` | Numeric UID and GID of the user launching Harbor |

The measured runtime used PyTorch 2.6.0 with CUDA 12.4 and FlashAttention 2.7.4.post1. Use distinct single-image samples for the development and holdout packs. Each pack contains `annotations.json` and images at the paths referenced in the annotations. [Runtime package versions](requirements-runtime.txt) · [Model](https://modelscope.cn/models/Qwen/Qwen3-VL-2B-Instruct) · [Dataset](https://modelscope.cn/datasets/FreedomIntelligence/ALLaVA-4V)

Run from this repository's root. The command stages the optimized source tree and mounts it read-only for the Harbor verifier.

```bash
export QWEN_CANDIDATE_DIR="$(mktemp -d)"
git archive HEAD LICENSE qwen-vl-finetune | tar -xf - -C "$QWEN_CANDIDATE_DIR"
chmod 755 "$QWEN_CANDIDATE_DIR"

harbor run -p tasks -i qwen3vl_allava -a nop -n 1 \
  --env-file /path/to/harbor.env \
  --extra-docker-compose "$PWD/replay.compose.yaml"
```

The trial writes its verdict and measured speedup to `verifier/check.json`.

## Upstream and license

Based on the Qwen3-VL fine-tuning code. [QwenLM/Qwen3-VL](https://github.com/QwenLM/Qwen3-VL) · [Apache 2.0](LICENSE)
