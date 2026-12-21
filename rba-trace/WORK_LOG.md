# Qwen3-VL on ALLaVA · Opus 5.5 engineering log

**Reconstructed on 2026-12-21 from the archived Claude Code session.** No contemporaneous `WORK_LOG.md` was found. The phases below group consecutive actions by experiment. Their titles and boundaries are editorial. They cover every shell request in the [sanitized session](sessions/01-claude.sanitized.jsonl.gz), including unsuccessful attempts. The model's own progress reports are at JSONL lines 1508, 2893, 3384 and 4569.

Harbor allocated 10 hours on one NVIDIA L20 on 2026-12-04, from 04:46:45 to 14:46:45 UTC. Claude Code ran through ReClaude with `claude-opus-5-5`. All times below are UTC. **Development timings** are seconds per optimizer update on public data. The **current Harbor result** is **11.051×, PASS / N2** for the audited source evaluated later. See the [review history](#review-summary) for the distinction.

Use [calls.tsv](calls.tsv) to look up a tool number. Request and result lines count from 1 after decompression. Each phase gives its first request time and inclusive call range. A shell exit code can hide a Python exception or reflect an expected difference from `diff`. The tool output is the primary evidence.

## Baseline on the public recipe

**04:46:50 UTC · calls 1–32**

Read the training code, data loader, benchmark entry points and recipe. The reference trains the full model with one example per micro-batch, eight accumulation steps and gradient checkpointing. The seed-42 run used 116 updates and reported windows of 2.97686, 3.02843 and 3.07947 s (call 32). The middle value, **3.02843 s**, is the local baseline.

Call 6 also tried to list the private verifier directory. The system returned `Permission denied`. The agent had access to the public development data.

## Measure launch overhead

**04:54:19 UTC · calls 33–51**

Build a scratch profiling worker, trace CPU and GPU work and inspect the distribution of text and vision shapes. Call 35 returned status 1 during profiling setup. The subsequent profiles showed gaps between kernels and substantial host overhead. This motivated retaining activations and reducing dispatches on short sequences.

## Failed Triton compilation and NVRTC alternative

**05:13:56 UTC · calls 52–62**

The Triton probe at call 52 could not find a C compiler. Test the CUDA driver and NVRTC from Python through `ctypes` and use that route to compile kernels at run time.

## Custom model and trainer

**05:24:20 UTC · calls 63–99**

Implement forward and backward for the vision tower, merger and decoder, compute logits only on supervised rows and keep activations for backward. Preserve the per-example losses, data order, learning-rate schedule and optimizer groups. The first NVRTC build reported two compiler diagnostics (66). A test mutated a leaf tensor under autograd (70) and the comparison script divided by zero (77). Repair the probes and continue testing. The container lacked `rsync` (95), so the next copy used `cp` (96).

## Defer weight gradients across the window

**05:54:23 UTC · calls 100–131**

Collect activation and gradient rows and compute larger matrix products for weight gradients. Accumulating in FP32 before BF16 rounding changes the rounding points. This is the reason for the current N2 classification. Explore cuBLASLt, fused normalization and cheaper kernel dispatch. One CPU-cost probe triggered a CUDA indexing assertion (111). A binding probe referenced a missing `gelu_backward` attribute (120).

## Reduce launch costs and time the first implementation

**06:22:57 UTC · calls 132–148**

Refine the fast training loop, test kernels and profile the resulting workload. The public timing in call 146 fell to **0.35062 s**. Further work focused on GEMMs and optimizer traffic.

## OOM and NaN investigation

**06:33:04 UTC · calls 149–154**

A norm comparison ran out of GPU memory in call 149. A mixed-input test then found NaNs in 624 fast gradient tensors and zero reference tensors (152). The fix excluded examples handled by the reference fallback from the fast buffer row counts. The same test reported zero NaN gradient tensors on either side (153). The kernel test completed at 154. This covered a specific fallback case and left the multi-group stream hazard described below undetected.

## Repeat the public checks

**06:37:43 UTC · calls 155–174**

The public comparison reported no structural differences and `bitwise: false` (157, 174). The reported two losses matched at the displayed precision. Seed 7 gave 0.34881 s (162) and the final seed-42 timing here was **0.35051 s** (174). A stable candidate record across repeats does not establish bitwise equivalence to upstream.

## Pipeline vision on a second CUDA stream

**06:55:09 UTC · calls 175–190**

Overlap vision computation with decoder work. The first schedule reached 0.31822 s (182), then **0.31171 s** (189). Copy the measured implementation into the submission at 190. The short public cases did not establish safe reuse of shared buffers between groups.

## Overlap clipping and optimizer work

**07:15:11 UTC · calls 191–217**

The first edit produced a syntax error (191). Repair the control flow and try stream priorities, chunked AdamW work and overlapping norm computation. A command timed out with status 124 (204). Later measurements were 0.30875 s (205) and **0.30553 s** (216).

## Tune input-gradient GEMMs and reduce timing spikes

**07:52:03 UTC · calls 218–246**

Select shape-specific cuBLASLt split-K configurations and freeze long-lived Python objects to reduce garbage collections during timing. Call 226 again found matching structure with a different parameter hash. Check the copied tree at 239. Call 246 reported 0.29759, 0.29771 and 0.29370 s, with a median of **0.29759 s**.

## Rejected full-window packing and front-loaded vision

**08:29:22 UTC · calls 247–324**

Packing all eight examples cut the isolated model computation from about 250 to 195 ms, but changed the first loss by roughly 0.2%. Running all vision forwards first took 0.305–0.313 s. Keep the previous submission. The scratch profiling script initially failed to import PyTorch (251). A trajectory reader sliced a null hash (289). Call 291 made a second attempt to list the private directory and again received `Permission denied`. Both attempts and responses are preserved in the session.

## Reset the scratch tree and isolate end-of-update costs

**09:20:46 UTC · calls 325–354**

Restore the experimental copy from the submission (325). Explore earlier weight-gradient flushes, faster column sums, norm ordering and down-projection kernels. A deterministic cuBLAS probe required a workspace configuration (339), then the launch wrapper tried to unpack two grid dimensions into three (340). The agent reported that saving about 3.3 ms of kernel work did not shorten the wall time.

## Schedule optimizer work around the next forward

**09:54:45 UTC · calls 355–374**

Issue language-model AdamW work after the next window's first vision forward. Split the sweep by matrix and wait immediately before the corresponding read. Copy the changes at 372 and measure **0.29666 s** and **0.29685 s** (373–374). The recorded losses and state hash matched the previous candidate. The change was small relative to the window variation.

## Output projection and patch embedding

**10:28:22 UTC · calls 375–397**

Tune the logits projection and replace the patch embedding convolution with a GEMM on padded channel-last inputs. The agent reported identical patch results for 509 tested sizes. The timing in call 397 was **0.29473 s**.

## Search vision and decoder forward configurations

**10:57:56 UTC · calls 398–423**

Sweep cuBLASLt algorithms against the existing forward outputs and retain compatible entries. Drop non-reproducible vision fc2 split-K entries. The public median reached **0.29092 s** (423).

## Tune strided gate and up projections

**11:34:01 UTC · calls 424–436**

Account for the destination stride when choosing forward kernels. Two experiments returned 0.2873 s (432). The next recorded median rose to 0.43604 s with windows of 0.43604, 0.44738 and 0.28406 s (435). A repeat measured **0.28765 s** (436). The outlier remains in the trace.

## Overlap vision AdamW by block

**11:51:20 UTC · calls 437–460**

Tune weight-gradient products and let the next vision forward start as individual vision blocks finish their optimizer work. A trace parser ran past its array bounds at 450. The timing in call 460 was **0.2854 s**.

## Pair decoder backwards

**12:21:39 UTC · calls 461–482**

Combine rows from two consecutive micro-batches for decoder backward GEMMs. The first edit hit an assertion (467) and a test called `_NS` with invalid arguments (472). The paired implementation changed gradient bits. Compare loss trajectories and moment statistics, then repeat timing. Calls 478 and 482 gave 0.2792 s and **0.2790 s**. The latter reported a reproducible candidate record.

## Share the output projection across a pair

**12:51:38 UTC · calls 483–505**

Profiling logs showed an undefined `os` name at 483. Share one logits GEMM across two micro-batches, retain separate losses and add them in order. Larger groups of three or four gave no speed benefit in the agent's tests. The copied tree produced **0.2768 s** at 505.

## Pair vision work and examine numerical changes

**13:30:19 UTC · calls 506–523**

In call 516 the displayed losses were equal, but 287 of 625 parameter gradients differed from the previous submission. In the trajectory comparison (520) the mean absolute difference from the reference mean was 0.0024 versus 0.0035 between references. The maximum was 0.0146 versus 0.0126. These are local diagnostics. The copied tree reproduced the tested record and measured **0.2649 s** (523).

## Test joint decoder forwards

**13:54:47 UTC · calls 524–540**

The naive joint projection disagreed with separate evaluation for 14 of 40 query pairs and 8 of 40 output pairs (525). Restrict joint execution to tested configurations. A comparison against the prior candidate found zero differences across 625 tensors (531). The submission measured **0.2619 s** at 540.

## Last submission update

**14:22:37 UTC · calls 541–548**

Tune paired query and output projections. Call 548 copied the updated `fast_lt.py` and `fast_model.py`, verified the copied tree and recorded losses of 1.7172 and 1.6546. Public windows were 0.2574, 0.2553 and 0.2606 s, giving **0.2574 s**. This was the last recorded promotion into the submission.

## Unsubmitted experiment at the deadline

**14:34:37 UTC · calls 549–556**

Try extending paired execution to key/value and gate/up projections in the scratch tree. The probe at 552 found zero differences across 625 tensors. Call 555 reported a matching record and launched timing. At 14:44:59 the agent requested a 168-second wait for two timing files. Harbor ended the 10-hour budget before a result was recorded for call 556. There is no later copy into the submission or recorded speedup for this prototype.

## Review summary

| Stage | Source | Harbor result |
| --- | --- | --- |
| December 4 agent output | [Original 10-hour snapshot](https://github.com/Lau-pq/Faster-qwen3vl/tree/a1767fdf5743989fe8354be16d41fead936f71f2) | [11.716×, 0.25524 s, originally N1](https://github.com/Lau-pq/Faster-qwen3vl/blob/78340aadc90997b809638e03d4674dbdd170fc75/results/check.json) · superseded |
| December 18 post-review replay | [Corrected snapshot](https://github.com/Lau-pq/Faster-qwen3vl/tree/004c6df5f7ad0fe3e22873f46b7ea8dc92862e0a) | [11.051×, 0.25458 s, PASS / N2](final_check.json) · current |

The [independent review](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/48) found a gradient race when a window crossed group boundaries, an unsafe position-gradient update and an undefined cuBLASLt accumulation coefficient. After the timed run, the project added both stream dependencies, fixed the coefficient and enforced single-GPU execution. The revised judge requires both seeds to succeed. The replay used a new pair of bracketing reference timings. The two speedup factors therefore have different denominators.

These changes and the [regression tests](../audit/README.md) occurred outside the recorded Opus session. The archive's `final_check.json` reproduces the [current Harbor evidence](../results/check.json). The 10-hour session documents how the original implementation was developed.
