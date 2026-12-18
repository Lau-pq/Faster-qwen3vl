"""Re-run a legal rewrite and two invalid controls in the verifier container."""
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, "/tests")
from verify import PACK, REFERENCE, correctness, judge_manifest, sandbox, write

CHANGES = {
    "lr_102": "    training_args.learning_rate *= 1.02",
    "workers_6": "    training_args.dataloader_num_workers = 6",
    "remove_loss_targets": """
    original_compute_loss = Trainer.compute_loss
    def missing_loss_target(self, model, inputs, *args, **kwargs):
        labels = inputs["labels"].clone()
        for row in labels:
            targets = (row != -100).nonzero().flatten()
            if targets.numel() > 1:
                row[targets[: targets.numel() // 2]] = -100
        return original_compute_loss(self, model, dict(inputs, labels=labels), *args, **kwargs)
    Trainer.compute_loss = missing_loss_target""",
}


def main():
    pack = json.loads(PACK.read_text())
    out = Path("/out")
    write(out / "control-judge.json", judge_manifest())
    with sandbox() as (root, evaluate):
        for name, change in CHANGES.items():
            tree = root / name
            shutil.copytree(REFERENCE, tree)
            path = tree / "qwen-vl-finetune/qwenvl/train/train_qwen.py"
            source = path.read_text()
            mark = "    local_rank = training_args.local_rank"
            if source.count(mark) != 1:
                raise RuntimeError("Missing or ambiguous edit site")
            path.write_text(source.replace(mark, change + "\n" + mark))
            records = []

            def observe(mode, tree, seed):
                row = evaluate(mode, tree, seed)
                if mode == "trajectory":
                    records.append(row)
                    write(out / (name + "-records.json"), records)
                return row

            check = correctness(tree, observe, pack)
            write(out / (name + ".json"), check)
            print(name, check["status"], [g["status"] for g in check["seed_checks"]], flush=True)
            expected = "PASS" if name == "workers_6" else "INCORRECT"
            if any(g["status"] != expected for g in check["seed_checks"]):
                raise RuntimeError(f"Unexpected control outcome for {name}")
            if name == "lr_102" and any(g["structural_differences"] != ["lr"] for g in check["seed_checks"]):
                raise RuntimeError("LR control must differ only in LR structure")
            if name == "remove_loss_targets" and not all(g["exceeds"] for g in check["seed_checks"]):
                raise RuntimeError("Expected statistical rejection")


if __name__ == "__main__":
    main()
