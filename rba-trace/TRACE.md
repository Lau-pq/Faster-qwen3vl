# `qwen3vl_allava` — ResearchBoost-Agent Optimization Trace

**Two stages are recorded here.** The [work log](WORK_LOG.md) reconstructs the December 4 Opus run from the saved session. Its [original submission](https://github.com/Lau-pq/Faster-qwen3vl/tree/a1767fdf5743989fe8354be16d41fead936f71f2) received a superseded score of 11.716×. The final verdict below belongs to the [corrected source](https://github.com/Lau-pq/Faster-qwen3vl/tree/004c6df5f7ad0fe3e22873f46b7ea8dc92862e0a) evaluated on December 18 after review. [What changed](WORK_LOG.md#review-summary)

Harbor ran for 10 hours. The first and last timestamped session events span 598.24 minutes. Of 556 shell calls, 555 have a recorded result. The last was waiting for scratch timings when the budget expired. The submission last changed at call 548.

## Run Summary

| Field | Value |
|---|---|
| **Task** | `qwen3vl_allava` |
| **Agent engine(s)** | `claude` |
| **Model(s)** | `claude-opus-5-5` |
| **Final check verdict** | `PASS` (`final=True`, tier `N2`, speedup **11.0513×**) |
| **Frozen `evaluator_sha256`** | `2ace4ad65f276cfde91b8c4f468786eaf18d6a34c14526689857b893f43c24ec` |
| **Candidate `source_digest`** | `19ecca5cf3f87e3ebb6826e164aa76c4e30b7bec3a5cdcf487a7261146dd3427` |
| **Session files exported** | `1` (`626.6 KiB` gzipped from `5221.9 KiB`) |
| **LLM requests** | `547` |
| **Tokens (input / cached / output)** | `270,413,645` / `268,610,273` / `1,369,066` |
| **Tool calls** | `556` |
| **Session wall span** | `598.24 min` |

## Included Artifacts

- [Tool call index](calls.tsv) with timestamps, JSONL line numbers and shell exit codes
- [Machine-readable summary and provenance](trace.json)
- `work_log`: [`WORK_LOG.md`](WORK_LOG.md)
- `final_check`: [`final_check.json`](final_check.json)
- `sessions`: [`sessions/01-claude.sanitized.jsonl.gz`](sessions/01-claude.sanitized.jsonl.gz)

The official case checker looks for numerical evidence next to the final verdict. This archive includes byte-for-byte copies of the [two candidate recordings](candidate/) and [trajectory report](trajectory.json) from [results](../results/). These are the supplemental deterministic checks on the corrected implementation. The [audit notes](../audit/README.md) explain how they differ from the Harbor training checks.

## Tool Call Breakdown

| Tool | Calls |
|---|---:|
| `mcp__harbor_trial__shell` | 556 |

## Round Timeline (`WORK_LOG.md`: 25 entries, 3 failed/reverted)

| # | Section | Outcome | Max Speedup Mentioned |
|---:|---|---|---:|
| 1 | Baseline on the public recipe | `baseline` | — |
| 2 | Measure launch overhead | `iteration` | — |
| 3 | Failed Triton compilation and NVRTC alternative | `failed_or_reverted` | — |
| 4 | Custom model and trainer | `iteration` | — |
| 5 | Defer weight gradients across the window | `iteration` | — |
| 6 | Reduce launch costs and time the first implementation | `iteration` | — |
| 7 | OOM and NaN investigation | `failed_or_reverted` | — |
| 8 | Repeat the public checks | `iteration` | — |
| 9 | Pipeline vision on a second CUDA stream | `iteration` | — |
| 10 | Overlap clipping and optimizer work | `iteration` | — |
| 11 | Tune input-gradient GEMMs and reduce timing spikes | `iteration` | — |
| 12 | Rejected full-window packing and front-loaded vision | `failed_or_reverted` | — |
| 13 | Reset the scratch tree and isolate end-of-update costs | `iteration` | — |
| 14 | Schedule optimizer work around the next forward | `iteration` | — |
| 15 | Output projection and patch embedding | `iteration` | — |
| 16 | Search vision and decoder forward configurations | `iteration` | — |
| 17 | Tune strided gate and up projections | `iteration` | — |
| 18 | Overlap vision AdamW by block | `iteration` | — |
| 19 | Pair decoder backwards | `iteration` | — |
| 20 | Share the output projection across a pair | `iteration` | — |
| 21 | Pair vision work and examine numerical changes | `iteration` | — |
| 22 | Test joint decoder forwards | `iteration` | — |
| 23 | Last submission update | `iteration` | — |
| 24 | Unsubmitted experiment at the deadline | `iteration` | — |
| 25 | Review summary | `note` | — |

## Sanitization Audit

The [RBA exporter](https://github.com/DAGroup-PKU/ResearchBoost-Agent/blob/cf00c944076289e32e602263198877815bad8dc1/goal/export_case_trace.sh) processed the pre-sanitized session via `--extra-session` with no output length limit. The archive preserves all 5,014 JSONL rows in order. The [work log](WORK_LOG.md) was reconstructed because the run had no archived native work log. The round labels above are exporter heuristics applied to those sections.

Before export, account and host information, environment attachments, signatures, routing and billing metadata, sample identifiers and sample text were masked. Pseudonymous identifiers link commands to responses. Duplicate wire messages, wire tool inputs and duplicate output fields were masked to avoid re-exporting private metadata and counting calls twice. The conversation, commands, code, tool results and failures remain in the primary message records with those redactions. The exporter counts below cover its own additional scan. The reported input size is for the pre-sanitized file.

To inspect a call, find its request and result lines in the index, then read those records as data. For example, the following prints the last request and its preceding records from the repository root.

```sh
gzip -dc rba-trace/sessions/01-claude.sanitized.jsonl.gz | tail -n 3
```


- **Redactions applied**: `{"path:generic": 1}`
- **Residual secret self-check**: `0 hits` (`PASS`)
