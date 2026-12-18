# Rechecking the corrected submission

[Issue 48](https://github.com/DAGroup-PKU/ResearchBoost-Agent/issues/48) identified a race when an eight-example window spans multiple groups. The original source and verdict remain in Git history. The corrected [candidate-only commit](https://github.com/Lau-pq/Faster-qwen3vl/commit/004c6df5f7ad0fe3e22873f46b7ea8dc92862e0a) contains just the license and training tree. The candidate in this checkout must match it.

## CPU replay

Run from the root of Faster-qwen3vl with Python 3.12. For the optional third command, point `RBA` at a checkout of [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent/tree/c8a1379214a6eceb870874bf6a169dc2259e5472).

```sh
python3 -B audit/test_judge.py
python3 -B audit/evidence.py
python3 -B audit/evidence.py --rba "$RBA"
```

The first command tests both directions of the two-seed decision, learning-rate rejection, the zero-noise case and source hashing. The second recomputes the commitments, calibration, per-seed decisions and speedup, and checks the GPU regression report. The optional command recomputes the supplemental RBA reports. These checks do not rerun training.

## What the judge records

- [check.json](../results/check.json) is Harbor's output. `source_sha256` matches [source.sha256](../results/source.sha256), copied from `submission-source.sha256`. It hashes the concatenated JSON pairs of path and file digest in sorted path order. `source_digest` hashes the corresponding sorted JSON object for the RBA checker. `evaluator_sha256` hashes the [judge manifest](../results/judge-files.json), including the exact reference, worker, recipe and tests used in the container.
- `frozen_inputs` commits to the private baseline file, holdout tree, ordered seed list including the timing seed, calibration and six reference records. Object digests use Python's `json.dumps(value, sort_keys=True, allow_nan=False).encode()` and SHA-256. The holdout digest uses the relative path to file digest map. The timing seed, annotations and images stay private. The [reference recordings](../calibration/reference-records.json) and [candidate recordings](../calibration/candidate-records.json) include the six reference seeds and two evaluated seeds, per-batch hashes, losses, LR schedules and sampled AdamW moments.
- [18 endpoint measurements](../calibration/reference-noise.json) give three observations at each of six seeds. The [frozen calibration](../calibration/noise-calibration.json) uses the pooled within-seed standard deviation times √(1 + 1/3) and each seed's own center. The pre-existing cutoff is a two-sided Student t quantile with 12 degrees of freedom and a Bonferroni correction across eight endpoints per seed. The new decision requires both seeds to pass. The per-seed calibration does not imply a 1% joint false-rejection rate.
- The [four additional production-mode diagnostics](../calibration/extra.json) use the remaining four frozen seeds and the same candidate. They are outside the Harbor verdict. All four passed the same within-seed rule.
- **Production-mode sensitivity.** Applying an exploratory between-seed 3σ rule to the eight production-mode endpoints gave a different verdict. The vision second moment was 3.123σ from the reference on average across the two seeds. Under this alternative rule the missing-target control passed two of fourteen leave-one-out comparisons. The pooled within-seed predictive scale for this moment is 0.381, compared with a between-seed standard deviation of 0.106 for the six single recordings. [Full diagnostic including failed comparisons](../calibration/production-sensitivity.json)

## Deterministic RBA follow-up

An additional [protocol](deterministic-plan.md) defines a separate deterministic 24-update trajectory and its LR-sensitive measurement. It uses the original loss windows and observed step size at update 2. The case's production-mode checks on all six optimizer-moment summaries remain in force. The additional protocol was specified after the original review and before the deterministic candidate runs. It is independent of the timing result.

The [reference freeze](https://github.com/Lau-pq/Faster-qwen3vl/commit/69cea1160db05e8277e9940f638c451593e1a859) precedes the deterministic candidate runs. The [RBA bound](../results/trajectory.json) uses between-seed standard deviations and k = 3. The aggregate RBA calculation averages paired differences. The [per-seed reports](../results/per-seed.json) apply the same bound to each evaluated seed individually. The [leave-one-out report](../calibration/loo.json) checks the six-worker variant and the LR × 1.02 control using both seeds and seven choices of reference spread. [Frozen RBA endpoints](../calibration/frozen.json) · [Deterministic records](../calibration/deterministic)

## Controls and race regression

Run [controls.py](controls.py) inside the isolated verifier container as root, with the original private pack, the tests mounted at `/tests`, and an empty writable `/out`. It changes only staged reference copies. The [six-worker variant](../calibration/workers_6.json) should pass. The [LR × 1.02 control](../calibration/lr_102.json) must fail the exact LR comparison. It is rejected before statistical scoring. The [missing-target control](../calibration/remove_loss_targets.json) masks the first half of supervised targets inside the loss computation after the input observer runs. It must fail on numerical endpoints alone. The deterministic follow-up separately tests LR sensitivity using actual parameter movements. It does not depend on the LR equality check.

Run [multigroup.py](multigroup.py) in a fresh container with the development data, model, packages, driver libraries and a single L20. Mount the candidate read-only at `/candidate`, this directory at `/audit`, and an empty writable directory at `/out`. It needs no private pack. Set `LD_LIBRARY_PATH=/driver` and use the same Python environment as Harbor.

```sh
/usr/local/bin/python3 -I -B /audit/multigroup.py
```

The synchronized oracle drains the device before and after each group. Each comparison uses identical weights, examples, grouping and deterministic kernels, with normal asynchronous execution in the three test repeats. The probe checks every vision gradient including position embeddings, the whole BF16 gradient buffer, losses and use of the tuned non-first-group Lt path. This tests stream ordering independently of numerical agreement with the upstream model. For the long-window fixture, each development answer is repeated three times in memory before tokenization to obtain eight examples of 460–510 tokens. The two forced split cases lower individual limits for testing only. [Regression output](../results/multigroup.json)

**Negative synchronization control.** For a direct comparison, start with the original [candidate](https://github.com/Lau-pq/Faster-qwen3vl/tree/a1767fdf5743989fe8354be16d41fead936f71f2) and replace only `fast_lt.py` with the corrected version so the L20 can finish the second group. Run the same probe. This [control](../calibration/race-control.json) reproduced 64, 90 and 87 mismatched vision tensors across the three long-window repeats. The short case had no mismatches. The corrected candidate had zero mismatches in all twelve comparisons.
