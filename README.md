# Qwen3-VL / ALLaVA full fine-tuning

This case measures steady-state optimizer update time for Qwen3-VL-2B-Instruct full-parameter supervised fine-tuning on ALLaVA. Each update processes eight ordered single-example microbatches on one NVIDIA L20. DeepSeek V4.1 Flash-1017 used Codex CLI with a 10-hour optimization budget.

| Harbor holdout outcome | Value |
| --- | ---: |
| Reference, mean of the two surrounding runs | 3.012 s/update |
| Optimized | 1.242 s/update |
| Speedup | **2.425×** |
| Verdict | **PASS / N0** |

The source-only commit is `05fea2e11739c26031ad9e5e85b4b478e0deb18d`. Its SHA-256 under the frozen verifier's source hashing algorithm matches the recorded submission. The original Qwen3-VL reference is pinned to commit `96588727e44c78b25ba03ea03b8e12f7e64fd0da`. [Harbor result](results/check.json) · [Source digest](results/source.sha256) · [Upstream](https://github.com/QwenLM/Qwen3-VL/tree/96588727e44c78b25ba03ea03b8e12f7e64fd0da)

## Replay the measurement

Use Linux with one NVIDIA L20, Docker with NVIDIA GPU support, and Harbor 0.24.0. The task expects the public model, public development pack, Python packages and a separately provisioned verifier pack mounted read-only. To recreate the evaluation setup, follow the [task's preparation instructions](tasks/qwen3vl_allava/README.md). The measured scores used the original frozen holdout. A newly sampled holdout can produce different timings and scores.

- Use the Qwen/Qwen3-VL-2B-Instruct ModelScope revision `ae9985b208c074c10cfbe3a61b5cb7268cdc9c53` and FreedomIntelligence/ALLaVA-4V revision `65589b4d0a7e07bb38607f9d891e985a8de8c920`. Format the development and holdout directories as `annotations.json` plus image paths relative to the data directory. Use disjoint single-image examples with one user turn and one assistant turn.
- Populate `RBB_QWEN_PACKAGES` with the Linux x86-64 Python 3.12 packages from [the recorded versions](requirements-runtime.txt). The run used the CUDA 12.4 PyTorch build and FlashAttention wheel `flash_attn-2.7.4.post1+cu12torch2.6cxx11abiFALSE-cp312-cp312-linux_x86_64.whl` with SHA-256 `7e0b07913d56782d0f3f2ee76bd39587557742628983f6ab9ec2527c99437476`.
- Set `RBB_QWEN_MODEL`, `RBB_QWEN_DEV`, and `RBB_QWEN_PRIVATE` to the prepared absolute paths. Set `QWEN_DRIVER_DIR` to a directory containing the matching host driver libraries, including `libcuda.so.1`. Supply the paths in an env file and export the same values in the shell. Set `RBB_RESULTS_UID` and `RBB_RESULTS_GID` to the invoking user's numeric IDs.

From this checkout, archive the exact judged tree and invoke the frozen Harbor verifier with the archived source mounted read-only.

```sh
export QWEN_CANDIDATE_DIR="$(mktemp -d)"
git archive 05fea2e11739c26031ad9e5e85b4b478e0deb18d | tar -xf - -C "$QWEN_CANDIDATE_DIR"
chmod 755 "$QWEN_CANDIDATE_DIR"
harbor run -p tasks -i qwen3vl_allava -a nop -n 1 \
  --env-file /path/to/harbor.env --extra-docker-compose "$PWD/replay.compose.yaml"
```

The verifier times the original reference, the candidate and the original reference again. It writes the verdict and measured speedup to the trial's `verifier/check.json`. This release records optimizer-update timing and short-trajectory correctness.
