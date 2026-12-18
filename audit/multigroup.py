"""L20 race regression. Run in the benchmark container with development data only."""
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import tempfile

os.environ.update(CUBLAS_WORKSPACE_CONFIG=":4096:8", WORLD_SIZE="1", RANK="0", LOCAL_RANK="0",
                  MASTER_ADDR="127.0.0.1", NCCL_SOCKET_IFNAME="lo", OMP_NUM_THREADS="2",
                  HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false", NVIDIA_TF32_OVERRIDE="0")
with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    os.environ["MASTER_PORT"] = str(sock.getsockname()[1])

TREE = Path("/candidate")
ROOT = TREE / "qwen-vl-finetune"
sys.path[:0] = ["/opt/researchboost/ws/bench", str(ROOT), str(ROOT / "qwenvl/train")]
import worker
import torch
from fast_trainer import FastTrainer


class Finished(Exception):
    pass


def run_window(engine, batches, limits):
    engine.MAX_T, engine.MAX_P, engine.MAX_R = limits
    engine.begin_update(batches)
    groups = engine._ctx.gsz
    losses = [engine.train_microbatch(b, 8) for b in batches]
    torch.cuda.synchronize()
    return groups, torch.stack(losses).cpu().tolist()


def compare(engine, label, batches, limits):
    # A fully drained group cannot be overwritten by the next side-stream forward.
    finish = engine._finish_group

    def serial(ctx, gi):
        torch.cuda.synchronize()
        finish(ctx, gi)
        torch.cuda.synchronize()

    engine._finish_group = serial
    try:
        groups, losses = run_window(engine, batches, limits)
    finally:
        engine._finish_group = finish
    if (len(groups) > 1) != (label != "single"):
        raise AssertionError((label, groups))
    ref = engine.flat_g.clone()
    params = list(engine.vis.named_parameters())
    if not any(n == "pos_embed.weight" for n, _ in params):
        raise AssertionError("Position gradients missing")
    if not torch.isfinite(ref).all() or not engine.pos_gE.count_nonzero():
        raise AssertionError("Invalid reference gradient")
    result = {"case": label, "limits": limits, "groups_T_P_R": groups,
              "vision_tensors": len(params), "total_tensors": len(engine.params), "repeats": []}
    for _ in range(3):
        current, values = run_window(engine, batches, limits)
        assert current == groups and values == losses
        mismatches = []
        for name, p in params:
            off = engine._off[id(p)]
            old = ref[off:off + p.numel()].view_as(p)
            if not torch.equal(old.view(torch.int16), p.grad.view(torch.int16)):
                err = (p.grad.float() - old.float()).norm() / old.float().norm().clamp_min(1e-30)
                mismatches.append([name, err.item()])
        same = torch.equal(ref.view(torch.int16), engine.flat_g.view(torch.int16))
        result["repeats"].append({"vision_mismatches": mismatches, "all_flat_gradients_bitwise": same})
    return result


@torch.no_grad()
def probe(self, *args, **kwargs):
    self.model.train()
    engine = self._ensure_engine()
    if not engine.lt.enabled:
        raise RuntimeError("The L20 Lt path must be enabled for this regression")
    short, long = [], []
    # Extend only in-memory development answers, before tokenization and mRoPE.
    # This fixture is never used for scoring or timing.
    for dest, copies, low, high in ((short, 1, 120, 260), (long, 3, 460, 510)):
        if copies > 1:
            for sample in self.train_dataset.list_data_dict:
                answer = sample["conversations"][-1]
                answer["value"] = "\n".join([answer["value"]] * copies)
        for i, batch in enumerate(self.get_train_dataloader()):
            t, p, r = engine._sizes(batch, engine.image_token_id)
            if p and r and low <= t <= high:
                dest.append(batch)
            if len(dest) == 8 or i == 1023:
                break
    if len(short) != 8 or len(long) != 8:
        raise RuntimeError(f"Not enough development batches: short={len(short)}, long={len(long)}")
    defaults = (engine.MAX_T, engine.MAX_P, engine.MAX_R)
    sizes = [engine._sizes(b, engine.image_token_id) for b in short]
    patch_limit = sum(x[1] for x in sizes[:4])
    row_limit = sum(x[2] for x in sizes[:4])
    cases = [("single", short, defaults), ("long", long, defaults),
             ("patch_split", short, (3072, patch_limit, 2048)), ("loss_split", short, (3072, 2048, row_limit))]
    results = []
    for label, inputs, limits in cases:
        results.append(compare(engine, label, inputs, limits))
        print(json.dumps(results[-1]), flush=True)
    # A non-first group must actually hit the tuned weight-gradient kernel.
    keys = [list(k) for k, v in engine.lt.cache.items()
            if k[0] == "wg" and v is not None and k[3] == results[1]["groups_T_P_R"][-1][0]]
    if not keys:
        raise AssertionError("Tuned non-first-group matmul was not exercised")
    report = {"device": torch.cuda.get_device_name(), "seed": 42, "deterministic": True,
              "test_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "non_first_lt_keys": keys, "cases": results}
    Path("/out/multigroup.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not all(row["all_flat_gradients_bitwise"] and not row["vision_mismatches"]
               for case in results for row in case["repeats"]):
        raise AssertionError("Asynchronous gradients differ from the synchronized run")
    raise Finished()


FastTrainer._inner_training_loop = probe
with tempfile.TemporaryDirectory() as work:
    try:
        worker.run("record", TREE, Path("/assets/development"), Path(work), 42)
    except Finished:
        print("PASS", flush=True)
    else:
        raise AssertionError("The gradient probe was not executed")
