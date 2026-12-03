# Qwen3-VL / ALLaVA

Single-GPU, full-parameter Qwen3-VL-2B-Instruct SFT. The reference is a clean export of [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL/tree/96588727e44c78b25ba03ea03b8e12f7e64fd0da/qwen-vl-finetune) at commit `96588727e44c78b25ba03ea03b8e12f7e64fd0da`.

The Compose mounts are read-only. Point them to the frozen public development pack, the model checkpoint, and a Python site-packages directory matching the frozen runtime. Provision the verifier data separately. Holdout annotations and baselines must be inaccessible to the agent account. Host-specific GPU device mappings belong in a Compose overlay.

## Prepare the verifier reference pack

Draw the holdout separately from the public development pack. In a fresh, offline
container built from `environment/`, attach the same model, pinned Python
packages, data mounts, GPU, and driver libraries as the final verifier. Mount the
holdout at `/opt/researchboost/private/data`, readable by `grader`. Bind these
additional paths for preparation:

| Host path | Container path | Access |
| --- | --- | --- |
| This task's `tests/` | `/tests` | Read-only |
| This task's `preparation/` | `/preparation` | Read-only |
| An empty private output directory | `/pack` | Read-write |

Run as root in that container.

```sh
/usr/local/bin/python3 -I -B /preparation/build_reference_pack.py
```

The builder records the reference on six seeds and repeats each seed twice to
calibrate within-seed variation. It writes `/pack/baseline.json` with the
`same_seed_calibration` required by the final verifier. Install the output as
`/opt/researchboost/private/baseline.json`, owned by root with mode `0400`. The
private directory must be traversable by `grader` and inaccessible to `agent`.
Mount the completed pack read-only during Harbor trials. Keep reference pack
outputs out of the task source.
