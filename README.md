# Faster-qwen3vl

**2.425× faster optimizer updates for Qwen3-VL-2B-Instruct full fine-tuning on ALLaVA, on one NVIDIA L20.** The optimized implementation passed the frozen Harbor verifier at **N0**.

| Implementation | Seconds per optimizer update ↓ | Speedup ↑ |
| --- | ---: | ---: |
| Qwen3-VL reference | 3.012 | 1.000× |
| **Faster-qwen3vl** | **1.242** | **2.425×** |

DeepSeek V4.1 Flash-1017 developed this implementation in a 10-hour Codex CLI run using the ResearchBoost-Agent vetting workflow. The recipe trains the vision tower, merger, and language model in BF16 with eight ordered single-example microbatches per update. [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) · [Harbor result](results/check.json)

## What changed

- **Training loop.** Keep activations to avoid recomputation, use six data-loading workers with prefetching, and skip DDP wrapping for a single process. [Training entry point](qwen-vl-finetune/qwenvl/train/train_qwen.py)
- **Vision and attention.** Reuse geometry-dependent vision tables, streamline the rotary embedding and FlashAttention paths, and use grouped tensor operations for gradient accumulation. [Trainer](qwen-vl-finetune/qwenvl/train/trainer.py)
- **Output head.** Compute vocabulary logits for supervised token positions and restore the full gradient layout for backward. [Output head](qwen-vl-finetune/qwenvl/train/fast_head.py)
- **Optimizer.** Fuse gradient clipping and the AdamW update in a vectorized CUDA kernel that preserves the reference BF16 rounding points. [Optimizer](qwen-vl-finetune/qwenvl/train/fast_opt.py)

## Benchmark and validation

Harbor runs the reference, the optimized implementation, and the reference again on held-out ALLaVA data. Each timing run skips 20 warm-up updates and takes the median of three windows of 32 updates. The speedup uses the mean of the two surrounding reference measurements.

The verifier checks the training structure, compares parameters and optimizer state bit for bit after two deterministic updates, and checks a 24-update production trajectory. The reported gain covers steady-state optimizer updates. End-to-end fine-tuning and downstream model quality were outside the benchmark scope. [Verifier](tasks/qwen3vl_allava/tests/verify.py) · [Training recipe](tasks/qwen3vl_allava/environment/workspace/bench/recipe.json)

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
