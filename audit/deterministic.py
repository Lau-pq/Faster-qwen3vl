"""Supplemental 24-step RBA trajectory, run once per seed in a fresh container."""
import json
import os
from pathlib import Path
import socket
import sys

sys.path[:0] = ["/audit", "/tests", "/opt/researchboost/ws/bench"]
from verify import PACK, REFERENCE, copy_source, sandbox, write
from controls import CHANGES

ARM, INDEX = sys.argv[1], int(sys.argv[2])
OUT = Path("/out") / f"{ARM}-{INDEX}.json"


def launch():
    import pwd
    import subprocess
    seed = json.loads(PACK.read_text())["seeds"][INDEX]
    grader = pwd.getpwnam("grader")
    with sandbox() as (root, _):
        tree = root / "tree"
        tree.mkdir(mode=0o755)
        digest, _ = copy_source(Path("/candidate") if ARM == "candidate" else REFERENCE, tree)
        if ARM in CHANGES:
            path = tree / "qwen-vl-finetune/qwenvl/train/train_qwen.py"
            mark = "    local_rank = training_args.local_rank"
            source = path.read_text()
            assert source.count(mark) == 1
            path.write_text(source.replace(mark, CHANGES[ARM] + "\n" + mark))
        elif ARM not in ("reference", "candidate"):
            raise ValueError(ARM)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = str(sock.getsockname()[1])
        work = root / "work"
        work.mkdir()
        os.chown(work, grader.pw_uid, grader.pw_gid)
        env = dict(PATH="/usr/local/bin:/usr/bin:/bin", HOME=str(work), RANK="0", WORLD_SIZE="1",
                   LOCAL_RANK="0", MASTER_ADDR="127.0.0.1", MASTER_PORT=port, OMP_NUM_THREADS="2",
                   HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false",
                   NVIDIA_TF32_OVERRIDE="0", LD_LIBRARY_PATH="/driver", NCCL_SOCKET_IFNAME="lo",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8")
        subprocess.run([sys.executable, "-I", "-B", __file__, ARM, str(INDEX), str(tree), str(seed)],
                       check=True, env=env, cwd=work, user=grader.pw_uid, group=grader.pw_gid, extra_groups=[])
        result = json.loads((work / "record.json").read_text())
        result.update(arm=ARM, seed_index=INDEX, base_source_sha256=digest)
        write(OUT, result)


def record(tree, seed):
    import worker
    import torch

    metrics = []

    class Observe(worker.Observe):
        def __init__(self, mode, limit):
            super().__init__(mode, 24)

        def on_pre_optimizer_step(self, args, state, control, **kwargs):
            super().on_pre_optimizer_step(args, state, control, **kwargs)
            if state.global_step == 1:
                # The first warmup step has LR zero. Sample before the first
                # nonzero step, independently of gradient magnitude and sign.
                self.samples = []
                for p in kwargs["model"].parameters():
                    if p.ndim >= 2 and p.numel() >= 65536:
                        self.samples.append((p, p.detach().reshape(-1)[::128].clone()))

        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == 2:
                opt = kwargs["optimizer"]
                opt = getattr(opt, "optimizer", opt)
                # Regress observed movement on the bias-corrected Adam direction.
                # No configured LR enters the measurement. Restrict to small
                # weights so a BF16 ULP is small relative to the update.
                sums = []
                for p, before in self.samples:
                    st = opt.state[p]
                    m, v = [st[key].reshape(-1)[::128].float() for key in ("exp_avg", "exp_avg_sq")]
                    d = (m / (1 - 0.9**2)) / ((v / (1 - 0.999**2)).sqrt() + 1e-8)
                    delta = before.float() - p.detach().reshape(-1)[::128].float()
                    keep = before.abs() < 2**-14
                    sums.append(torch.stack([(d * delta * keep).sum(), (d.square() * keep).sum(), keep.sum()]))
                xy, xx, count = torch.stack(sums).double().sum(0).tolist()
                assert count > 1000 and xx > 0
                metrics.append(dict(xy=xy, xx=xx, count=int(count), realized_step=xy / xx))
                del self.samples
            return super().on_step_end(args, state, control, **kwargs)

    worker.Observe = Observe
    # Keep the deterministic path, including FlashAttention's deterministic backward.
    row = worker.run("record", tree, Path("/opt/researchboost/private/data"), Path.cwd(), seed)
    assert row["updates"] == 24 and len(metrics) == 1
    row.update(measurement=metrics[0], deterministic=True)
    write(Path("record.json"), row)


if __name__ == "__main__":
    if len(sys.argv) == 3:
        launch()
    else:
        record(Path(sys.argv[3]), int(sys.argv[4]))
