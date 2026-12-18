"""Recompute the public evidence without GPUs or access to the private examples."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile

TASK = Path("tasks/qwen3vl_allava")
sys.path[:0] = [str(TASK / path) for path in ("tests", "environment/workspace/bench", "preparation")]
import verify
from build_reference_pack import fit_reference_noise

OUT = Path("results")
CONTROL = Path("calibration")
CASES = ("reference", "candidate", "workers_6", "remove_loss_targets")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            compare(a[key], b[key])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            compare(x, y)
    elif isinstance(a, float):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12), (a, b)
    else:
        assert a == b, (a, b)


def check():
    report = read(OUT / "check.json")
    assert report["status"] == "PASS" and report["final"] is True
    assert report["correctness"]["status"] == "PASS"
    assert report["correctness"]["max_z"] == max(g["max_z"] for g in report["correctness"]["seed_checks"])
    manifest = OUT / "judge-files.json"
    assert sha(manifest) == report["evaluator_sha256"]
    for name, value in read(manifest)["code"].items():
        assert sha(Path(name)) == value, name
    files = [Path("LICENSE"), *Path("qwen-vl-finetune").rglob("*")]
    source = {p.as_posix(): sha(p) for p in sorted(files) if p.is_file() and "__pycache__" not in p.parts}
    digest = hashlib.sha256()
    for path, value in source.items():
        digest.update(json.dumps([path, value]).encode())
    assert digest.hexdigest() == (OUT / "source.sha256").read_text().strip() == report["source_sha256"]
    assert verify.json_hash(source) == report["source_digest"]
    frozen = report["frozen_inputs"]
    rows = {name: read(CONTROL / (name + "-records.json")) for name in (*CASES, "lr_102")}
    reference = rows["reference"]
    assert [verify.json_hash(r) for r in reference] == frozen["reference_sha256"]
    calibration = read(CONTROL / "noise-calibration.json")
    assert verify.json_hash(calibration) == frozen["calibration_sha256"]
    repeats = read(CONTROL / "reference-noise.json")["reference_endpoints"]
    compare([verify.endpoints(r) for r in reference], [group[0] for group in repeats])
    compare(fit_reference_noise(repeats), calibration)
    seeds = [r["seed"] for r in reference]
    assert len(set(seeds)) == len(seeds) == 6
    pack = dict(trajectories=reference, same_seed_calibration=calibration, seeds=seeds)
    for name, expected in (("candidate", "PASS"), ("lr_102", "INCORRECT"),
                           ("workers_6", "PASS"), ("remove_loss_targets", "INCORRECT")):
        result = report["correctness"] if name == "candidate" else read(CONTROL / (name + ".json"))
        assert [r["seed"] for r in rows[name]] == seeds[:2]
        by_seed = {r["seed"]: r for r in rows[name]}
        checks = [verify.trajectory_gate(None, lambda mode, tree, seed: by_seed[seed], pack, i) for i in (0, 1)]
        compare(checks, result["seed_checks"])
        assert result["status"] == expected and all(g["status"] == expected for g in checks)
        if name == "lr_102":
            assert all(g["structural_differences"] == ["lr"] for g in checks)
            for original, changed in zip(reference, rows[name]):
                compare([[g[0] * 1.02 for g in step] for step in original["lr"]],
                        [[g[0] for g in step] for step in changed["lr"]])
        elif name == "remove_loss_targets":
            assert all(g["exceeds"] for g in checks)
    extra = read(CONTROL / "extra.json")
    assert extra["source_digest"] == report["source_digest"] and extra["source_sha256"] == digest.hexdigest()
    assert [r["seed"] for r in extra["records"]] == seeds[2:]
    compare([verify.trajectory_gate(None, lambda mode, tree, seed: row, pack, i)
             for i, row in enumerate(extra["records"], 2)], extra["checks"])
    assert all(g["status"] == "PASS" for g in extra["checks"])
    timing = report["performance"]
    a, c = timing["reference_seconds_per_update"]
    compare((a + c) / 2 / timing["candidate_seconds_per_update"], timing["speedup"])
    compare(abs(a - c) / ((a + c) / 2), timing["reference_spread"])
    compare(read(OUT / "reward.json"), {"accepted": 1, "speedup": timing["speedup"]})
    assert report["correctness"]["tier"] == report["correctness"]["measured_tier"] == "N2"
    assert 0 <= timing["reference_spread"] <= 0.03 and timing["speedup"] > timing["minimum_measurable_speedup"]
    regression = read(OUT / "multigroup.json")
    assert regression["test_sha256"] == sha(Path("audit/multigroup.py"))
    assert regression["non_first_lt_keys"] and regression["device"] == "NVIDIA L20"
    assert {case["case"] for case in regression["cases"]} == {"single", "long", "patch_split", "loss_split"}
    long = next(case for case in regression["cases"] if case["case"] == "long")
    assert long["limits"] == [3072, 2048, 2048] and sum(g[0] for g in long["groups_T_P_R"]) == 3852
    assert any(k[3] == long["groups_T_P_R"][-1][0] for k in regression["non_first_lt_keys"])
    for case in regression["cases"]:
        assert (len(case["groups_T_P_R"]) == 1) == (case["case"] == "single")
        assert len(case["repeats"]) == 3 and case["vision_tensors"] == 315 and case["total_tensors"] == 625
        assert all(r["all_flat_gradients_bitwise"] and not r["vision_mismatches"] for r in case["repeats"])
    negative = read(CONTROL / "race-control.json")
    assert negative["test_sha256"] == regression["test_sha256"]
    assert len(negative["cases"]) == len(regression["cases"])
    for bad, good in zip(negative["cases"], regression["cases"]):
        assert bad["case"] == good["case"] and bad["groups_T_P_R"] == good["groups_T_P_R"]
        if bad["case"] == "long":
            assert [len(row["vision_mismatches"]) for row in bad["repeats"]] == [64, 90, 87]
    print("Source, judge, reference calibration, both seeds, controls and reported speedup verified.")
    return rows


def rba_export(rows, generate):
    from numerics import trajectory

    def emit(path, value):
        if generate:
            path.parent.mkdir(parents=True, exist_ok=True)
            verify.write(path, value)
        else:
            compare(value, read(path))

    # Retain the initial production-mode sensitivity analysis, with both its
    # failed 3-sigma result and its failed leave-one-out cases.
    with tempfile.TemporaryDirectory() as work:
        paths = {arm: Path(work) / arm for arm in CASES}
        spec = {"endpoints": read(Path("audit/rba-spec.json"))["endpoints"][:2]}
        for key in sorted(verify.endpoints(rows["reference"][0])):
            if "_moment_" in key:
                spec["endpoints"].append({"name": key, "loss": key, "steps": [24, 25]})
        for arm, directory in paths.items():
            directory.mkdir()
            for row in rows[arm]:
                steps = loss_steps(row)
                steps[-1]["losses"].update({k: v for k, v in verify.endpoints(row).items() if "_moment_" in k})
                verify.write(directory / f'seed-{row["seed"]}.r0.json', recording(row, steps))
        frozen = trajectory.freeze(paths["reference"], spec, k=3.0)
        loo = trajectory.leave_one_out(frozen, [paths["workers_6"]], [paths["remove_loss_targets"]], k=3.0)
        loo = json.loads(json.dumps(loo).replace(work + "/", ""))
        emit(CONTROL / "production-sensitivity.json", {
            "frozen": frozen, "two_seed_bound": trajectory.bound(frozen, paths["candidate"], k=3.0),
            "leave_one_out": loo})

    frozen = freeze_reference(trajectory, emit)
    controls = []
    for arm, directory in [("candidate", OUT / "candidate"), ("workers_6", CONTROL / "workers_6"),
                           ("lr_102", CONTROL / "lr_102")]:
        for i in range(2):
            row = deterministic_row(arm, i)
            ref = deterministic_row("reference", i)
            assert verify.exact_difference(row, ref) == (["lr"] if arm == "lr_102" else [])
            if arm == "candidate":
                assert row["base_source_sha256"] == read(OUT / "check.json")["source_sha256"]
            else:
                assert row["base_source_sha256"] == ref["base_source_sha256"]
            emit_record(row, directory, emit)
        if arm != "candidate":
            controls.append(directory)
    report = trajectory.bound(frozen, OUT / "candidate", k=3.0)
    emit(OUT / "trajectory.json", report)
    judgments = []
    for seed in report["seeds"]:
        only = dict(frozen, reference_values={str(seed): frozen["reference_values"][str(seed)]})
        judgments.append(trajectory.bound(only, OUT / "candidate", k=3.0))
    emit(OUT / "per-seed.json", {"gate3": judgments})
    loo = trajectory.leave_one_out(frozen, [controls[0]], [controls[1]], k=3.0)
    emit(CONTROL / "loo.json", loo)
    print("Deterministic RBA bound:", report["verdict"], "LOO:", loo["ok"])
    assert report["verdict"] == "equivalent" and all(r["verdict"] == "equivalent" for r in judgments)
    assert loo["ok"]


def loss_steps(row):
    assert len(row["loss"]) == 24
    return [{"step": i, "losses": {"loss": x}} for i, x in enumerate(row["loss"], 1)]


def recording(row, steps):
    return {"schema": "numerics-trajectory@1", "case": {"seed": row["seed"]}, "rank": 0, "steps": steps}


def deterministic_row(arm, i):
    row = read(CONTROL / "deterministic" / f"{arm}-{i}.json")
    base = read(CONTROL / "reference-records.json")[i]
    assert row["seed"] == base["seed"]
    assert row["updates"] == 24 and row["data"] == base["data"] and len(row["data"]) == 192
    assert row["state"]["layout"] == base["state"]["layout"]
    assert row["state"]["hash"] and all(math.isfinite(value) for value in row["loss"])
    factor = 1.02 if arm == "lr_102" else 1.0
    compare([[g[0] * factor for g in step] for step in base["lr"]],
            [[g[0] for g in step] for step in row["lr"]])
    assert row["arm"] == arm and row["deterministic"] and row["seed_index"] == i
    m = row["measurement"]
    assert m["count"] > 1000 and m["xx"] > 0
    compare(m["xy"] / m["xx"], m["realized_step"])
    return row


def emit_record(row, directory, emit):
    steps = loss_steps(row)
    steps[1]["losses"]["realized_step"] = row["measurement"]["realized_step"]
    emit(directory / f'seed-{row["seed"]}.r0.json', recording(row, steps))


def freeze_reference(trajectory, emit):
    directory = CONTROL / "reference"
    for i in range(6):
        emit_record(deterministic_row("reference", i), directory, emit)
    frozen = trajectory.freeze(directory, read(Path("audit/rba-spec.json")), k=3.0)
    # Do not let an export replace an already frozen spread.
    if (CONTROL / "frozen.json").exists():
        compare(frozen, read(CONTROL / "frozen.json"))
    else:
        emit(CONTROL / "frozen.json", frozen)
    return frozen


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rba", type=Path, help="Local ResearchBoost-Agent checkout with numerics/")
    parser.add_argument("--generate", action="store_true", help="Write the supplemental RBA files")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so all checks execute")
    rows = check()
    if args.rba:
        sys.path.insert(0, str(args.rba.resolve()))
        rba_export(rows, args.generate)
