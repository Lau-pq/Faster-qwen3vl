"""One training run with the pinned recipe and a trusted observation callback."""
import argparse
from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
import runpy
import statistics
import sys
import time

sys.path.append("/opt/qwen-packages")
import torch
import transformers


BENCH = Path(__file__).resolve().parent
RECIPE = json.loads((BENCH / "recipe.json").read_text())
MODEL = "/assets/Qwen3-VL-2B-Instruct"


def digest_tensor(digest, tensor):
    tensor = tensor.detach().contiguous().cpu()
    digest.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
    digest.update(tensor.view(torch.uint8).reshape(-1).numpy().tobytes()
                  if tensor.ndim else tensor.reshape(1).view(torch.uint8).numpy().tobytes())


def measure_state(model, optimizer, exact):
    spec, signals = {}, {}
    digest = hashlib.sha256()
    for name, parameter in sorted(model.named_parameters()):
        state = optimizer.state.get(parameter, {})
        spec[name] = [list(parameter.shape), str(parameter.dtype),
                      {key: str(state[key].dtype) for key in ("exp_avg", "exp_avg_sq", "step") if key in state}]
        if parameter.requires_grad and not {"exp_avg", "exp_avg_sq", "step"} <= set(state):
            raise RuntimeError(f"No AdamW state for {name}")
        if exact:
            digest.update(name.encode())
            digest_tensor(digest, parameter)
            for key, value in sorted(state.items()):
                if isinstance(value, torch.Tensor):
                    digest.update(key.encode())
                    digest_tensor(digest, value)
        if parameter.ndim >= 2 and parameter.numel() >= 512 and "exp_avg" in state:
            group = ("merger" if ".merger." in name else
                     "vision" if name.startswith("model.visual.") else "text")
            samples = signals.setdefault(group, [])
            values = [state[key].detach().flatten()[::max(parameter.numel() // 256, 1)][:256].float()
                      for key in ("exp_avg", "exp_avg_sq")]
            samples.append(torch.stack([value.square().mean() for value in values]))
    summary = {k: torch.stack(v).mean(dim=0).sqrt().cpu().tolist() for k, v in signals.items()}
    for group in ("vision", "merger", "text"):
        if group not in summary:
            raise RuntimeError(f"No trainable parameters sampled for {group}")
    return {"layout": hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest(),
            "hash": digest.hexdigest() if exact else None, "moments": summary}


class Observe(transformers.TrainerCallback):
    def __init__(self, mode, limit):
        self.mode, self.limit = mode, limit
        self.data = []
        self.lr = []
        self.windows = []
        self.final_state = None
        timing = RECIPE["timing"]
        size = timing["updates_per_window"]
        self.boundaries = set(range(timing["warmup_updates"], self.limit + 1, size))

    def on_pre_optimizer_step(self, args, state, control, **kwargs):
        if self.mode != "time":
            self.lr.append([
                [group["lr"], list(group["betas"]), group["eps"], group["weight_decay"]]
                for group in kwargs["optimizer"].param_groups
            ])

    def on_step_end(self, args, state, control, **kwargs):
        if self.mode == "time" and state.global_step in self.boundaries:
            torch.cuda.synchronize()
            self.windows.append(time.perf_counter())
        if state.global_step == self.limit:
            if self.mode != "time":
                optimizer = kwargs["optimizer"]
                self.final_state = measure_state(kwargs["model"], getattr(optimizer, "optimizer", optimizer),
                                                 self.mode == "record")
            control.should_training_stop = True
        return control

    def capture(self, batch):
        digest = hashlib.sha256()
        for key in ("input_ids", "labels", "attention_mask", "pixel_values",
                    "image_grid_thw", "position_ids"):
            value = batch.get(key)
            if value is not None:
                digest.update(key.encode())
                digest_tensor(digest, value)
        self.data.append(digest.hexdigest())


def run(mode, tree, data, output, seed):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("The benchmark expects exactly one CUDA device")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if mode == "record":
        torch.use_deterministic_algorithms(True)
        import flash_attn
        import flash_attn.flash_attn_interface as interface
        for name in ("flash_attn_func", "flash_attn_varlen_func"):
            original = getattr(interface, name)

            def deterministic(*args, original=original, **kwargs):
                kwargs["deterministic"] = True
                return original(*args, **kwargs)
            setattr(interface, name, deterministic)
            setattr(flash_attn, name, deterministic)

    options = dict(RECIPE["train_args"], seed=str(seed), data_seed=str(seed))
    observer = Observe(mode, {"record": 2, "trajectory": 24, "time": int(options["max_steps"])}[mode])
    root = tree / "qwen-vl-finetune"
    sys.path[:0] = [str(root), str(root / "qwenvl/train")]
    from qwenvl.data import data_dict
    data_dict["allava_reference"] = {"annotation_path": str(data / "annotations.json"), "data_path": str(data)}
    entry = root / RECIPE["entry"]
    sys.argv = [str(entry), "--model_name_or_path", MODEL, "--dataset_use", "allava_reference",
                "--output_dir", str(output / "trainer")]
    for key, value in options.items():
        sys.argv.extend([f"--{key}", value])
    torch.distributed.init_process_group(backend="nccl", timeout=timedelta(seconds=90))
    try:
        train = runpy.run_path(str(entry))["train"]
        upstream = train.__globals__["Trainer"]

        class ObservedTrainer(upstream):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.add_callback(observer)

            def training_step(self, model, inputs, *args, **kwargs):
                if mode != "time":
                    observer.capture(inputs)
                return super().training_step(model, inputs, *args, **kwargs)

        train.__globals__["Trainer"] = ObservedTrainer
        train.__globals__["safe_save_model_for_hf_trainer"] = lambda **_: None
        train(attn_implementation=RECIPE["attention"])
        state = json.loads((output / "trainer/trainer_state.json").read_text())
        rows = [row for row in state["log_history"] if "loss" in row]
        if state["global_step"] != observer.limit or len(rows) != observer.limit:
            raise RuntimeError("Incorrect number of optimizer updates")
        loss = [float(row["loss"]) for row in rows]
        if not all(math.isfinite(x) and x > 0 for x in loss):
            raise RuntimeError("Invalid training loss")
        result = {"mode": mode, "seed": seed, "updates": observer.limit}
        if mode == "time":
            size = RECIPE["timing"]["updates_per_window"]
            windows = [(b - a) / size for a, b in zip(observer.windows, observer.windows[1:])]
            if len(windows) != RECIPE["timing"]["windows"] or min(windows) <= 0:
                raise RuntimeError("Incorrect timing windows")
            result.update(windows=windows, seconds_per_update=statistics.median(windows))
        else:
            result.update(data=observer.data, lr=observer.lr, loss=loss, state=observer.final_state)
        return result
    finally:
        torch.distributed.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["record", "trajectory", "time"])
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--seed", required=True, type=int)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False)
    result = run(args.mode, args.tree, args.data, args.out, args.seed)
    (args.out / "result.json").write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
