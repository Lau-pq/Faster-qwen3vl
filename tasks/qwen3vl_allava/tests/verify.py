"""Validate a source snapshot in Harbor's offline verifier."""
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import pwd
import shutil
import signal
import stat
import statistics
import sys
import tempfile
import time

sys.path.insert(0, "/opt/researchboost/ws/bench")
from bench import PRIVATE, REFERENCE, exact_difference, worker

LOGS = Path("/logs/verifier")
SUBMISSION = Path("/submission/qwen3vl_allava")
PACK = PRIVATE / "baseline.json"
SEED_COUNT = 6
MIN_SPEEDUP = 1.02


def terminate(user):
    uid = pwd.getpwnam(user).pw_uid
    for _ in range(20):
        active = []
        for proc in Path("/proc").iterdir():
            if not proc.name.isdecimal():
                continue
            try:
                status = (proc / "status").read_text()
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            if (f"\nUid:\t{uid}\t" in status and "\nState:\tZ" not in status):
                active.append(int(proc.name))
        if not active:
            return
        for pid in active:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        time.sleep(0.1)
    raise RuntimeError(f"Processes for {user} remain after termination")


def copy_source(source, dest):
    if source.is_symlink() or not source.is_dir():
        raise ValueError("Submission must be a regular directory")
    total = 0
    digest = hashlib.sha256()
    for path in sorted(source.rglob("*")):
        relative = path.relative_to(source)
        if any(part in {".git", "__pycache__"} for part in relative.parts):
            continue
        target = dest / relative
        info = path.lstat()
        if stat.S_ISDIR(info.st_mode):
            target.mkdir(parents=True, exist_ok=True)
            target.chmod(0o755)
            continue
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"Unsupported source file: {relative}")
        total += info.st_size
        if total > 64 * 1024 * 1024:
            raise ValueError("Submission exceeds 64 MiB")
        data = path.read_bytes()
        target.write_bytes(data)
        target.chmod(0o755 if info.st_mode & 0o111 else 0o644)
        digest.update(json.dumps([relative.as_posix(), hashlib.sha256(data).hexdigest()]).encode())
    return digest.hexdigest()


@contextmanager
def sandbox():
    account = pwd.getpwnam("grader")
    with tempfile.TemporaryDirectory(prefix="judge-", dir="/run/researchboost") as directory:
        root = Path(directory)
        root.chmod(0o711)

        def evaluate(mode, tree, seed):
            terminate("grader")
            with tempfile.TemporaryDirectory(prefix="worker-", dir=root) as directory:
                run = Path(directory)
                os.chown(run, account.pw_uid, account.pw_gid)
                try:
                    value = worker(mode, tree, PRIVATE / "data", run / "output", seed,
                                   identity=dict(user=account.pw_uid, group=account.pw_gid,
                                                 extra_groups=[], umask=0o077))
                    return value
                finally:
                    terminate("grader")

        yield root, evaluate


def endpoints(result):
    loss = result["loss"]
    data = {"training_loss": statistics.fmean(loss), "tail_loss": statistics.fmean(loss[-8:])}
    for group, values in result["state"]["moments"].items():
        for i, value in enumerate(values):
            data[f"{group}_moment_{i + 1}"] = math.log(max(value, 1e-32))
    return data


def trajectory_gate(tree, evaluate, pack, seed_index):
    candidate = evaluate("trajectory", tree, pack["seeds"][seed_index])
    reference = pack["trajectories"][seed_index]
    differences = exact_difference(candidate, reference)
    if differences:
        return {"structural_differences": differences}
    current = endpoints(candidate)
    calibration = pack["same_seed_calibration"]
    means = calibration["reference_mean"][seed_index]
    if set(current) != set(means):
        raise RuntimeError("The trajectory endpoint schema changed")
    z = {}
    for key, value in current.items():
        center = means[key]
        scale = calibration["predictive_scale"][key]
        z[key] = abs(value - center) / scale if scale else (0.0 if value == center else None)
    limit = calibration["critical_t"]
    return {"z": z, "exceeds": any(value is None or value > limit for value in z.values()),
            "max_z": max((value for value in z.values() if value is not None), default=None)}


def correctness(tree, evaluate, pack, *, details=False):
    primary = trajectory_gate(tree, evaluate, pack, 0)
    if "structural_differences" in primary:
        return dict(primary, status="INCORRECT")
    gates = [primary]
    if primary["exceeds"]:
        replay = trajectory_gate(tree, evaluate, pack, 1)
        if "structural_differences" in replay:
            return dict(replay, status="INCORRECT")
        gates.append(replay)
        if replay["exceeds"]:
            result = {"status": "INCORRECT", "gate": "same_seed_trajectory",
                      "max_z": max((gate["max_z"] for gate in gates if gate["max_z"] is not None), default=None)}
            if details:
                result["seed_checks"] = gates
            return result
    exact = pack.get("deterministic_record")
    tier = "N1"
    if exact:
        # Some valid production kernels cannot run with deterministic algorithms.
        try:
            candidate_exact = evaluate("record", tree, pack["seeds"][0])
        except RuntimeError as error:
            if "deterministic" not in str(error).lower():
                raise
        else:
            if (not exact_difference(candidate_exact, exact) and
                    candidate_exact["state"]["hash"] == exact["state"]["hash"] and
                    candidate_exact["loss"] == exact["loss"]):
                tier = "N0"
    result = {"status": "PASS", "tier": tier, "max_z": gates[-1]["max_z"]}
    if details:
        result["seed_checks"] = gates
    return result



def final(tree, evaluate, pack):
    correct = correctness(tree, evaluate, pack)
    if correct["status"] != "PASS":
        return {"status": "INCORRECT", "correctness": correct, "final": True}
    seed = pack["timing_seed"]
    a = evaluate("time", REFERENCE, seed)["seconds_per_update"]
    b = evaluate("time", tree, seed)["seconds_per_update"]
    c = evaluate("time", REFERENCE, seed)["seconds_per_update"]
    ref = statistics.fmean((a, c))
    spread = abs(a - c) / ref
    performance = {"speedup": ref / b, "reference_seconds_per_update": [a, c],
                   "candidate_seconds_per_update": b, "reference_spread": spread,
                   "minimum_measurable_speedup": max(MIN_SPEEDUP, 1 + 2 * spread)}
    result = {"performance": performance, "correctness": correct, "final": True}
    frozen = statistics.fmean(pack["reference_timing"])
    if spread > 0.03 or any(abs(value / frozen - 1) > 0.08 for value in (a, c)):
        return dict(result, status="INVALID")
    if result["performance"]["speedup"] < result["performance"]["minimum_measurable_speedup"]:
        return dict(result, status="UNAVAILABLE")
    return dict(result, status="PASS")


def calibrate(evaluate, out):
    import secrets

    seeds = []
    while len(seeds) < SEED_COUNT + 1:
        seed = secrets.randbelow(2 ** 31)
        if seed not in seeds:
            seeds.append(seed)
    exact = None
    try:
        records = [evaluate("record", REFERENCE, seeds[0]) for _ in range(2)]
        if (not exact_difference(*records) and records[0]["state"]["hash"] == records[1]["state"]["hash"]
                and records[0]["loss"] == records[1]["loss"]):
            exact = records[0]
    except RuntimeError as error:
        if "deterministic" not in str(error).lower():
            raise
        print("Reference cannot enable deterministic algorithms. N1 calibration will continue.", flush=True)
    print(f"Deterministic reference: {'N0 eligible' if exact else 'N1 only'}", flush=True)
    paths = []
    for index, seed in enumerate(seeds[:-1], 1):
        paths.append(evaluate("trajectory", REFERENCE, seed))
        if len(paths[-1]["data"]) != 8 * paths[-1]["updates"] or len(paths[-1]["lr"]) != paths[-1]["updates"]:
            raise RuntimeError("The reference did not run the expected optimizer and microbatch counts")
        print(f"Reference trajectory {index}/{SEED_COUNT} completed.", flush=True)
    times = []
    for index in range(2):
        times.append(evaluate("time", REFERENCE, seeds[-1])["seconds_per_update"])
        print(f"Held-out reference timing {index + 1}/2 completed.", flush=True)
    if abs(times[0] - times[1]) / statistics.fmean(times) > 0.03:
        raise RuntimeError("Held-out reference A/A exceeded 3%")
    payload = {"seeds": seeds[:-1], "timing_seed": seeds[-1], "reference_timing": times,
               "deterministic_record": exact, "trajectories": paths}
    out.write_text(json.dumps(payload, allow_nan=False) + "\n")


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def main():
    os.umask(0o077)
    if len(sys.argv) > 1:
        if sys.argv[1:] != ["--calibrate", "/pack/baseline.json"]:
            raise ValueError("Unexpected verifier arguments")
        with sandbox() as (_, evaluate):
            calibrate(evaluate, Path(sys.argv[2]))
        return
    terminate("agent")
    host_uid = int(os.environ.get("RBB_RESULTS_UID", "0"))
    host_gid = int(os.environ.get("RBB_RESULTS_GID", str(host_uid)))
    if LOGS.is_symlink() or not LOGS.is_dir():
        raise ValueError("Invalid verifier log directory")
    for sibling in (LOGS.parent / "agent", LOGS.parent / "artifacts"):
        if sibling.is_dir() and not sibling.is_symlink():
            os.chown(sibling, 0, 0)
            os.chmod(sibling, 0o700)
    os.chown(LOGS, 0, 0)
    for name in ("reward.json", "reward.txt", "check.json", "submission-source.sha256"):
        (LOGS / name).unlink(missing_ok=True)
    # The host result directory stays private while the verifier runs.
    os.chmod(LOGS, 0o700)
    try:
        switches = Path("/submission/switches.json")
        if switches.is_symlink() or switches.stat().st_size > 4096 or json.loads(switches.read_text()) != {"environment": {}}:
            raise ValueError("Only source changes are accepted")
        with sandbox() as (root, evaluate):
            tree = root / "submission"
            tree.mkdir(mode=0o755)
            tree.chmod(0o755)
            source_hash = copy_source(SUBMISSION, tree)
            (LOGS / "submission-source.sha256").write_text(source_hash + "\n")
            result = final(tree, evaluate, json.loads(PACK.read_text()))
        write(LOGS / "check.json", result)
        if result["status"] == "INVALID":
            raise RuntimeError("Reference timing drifted")
        accepted = int(result["status"] == "PASS")
        write(LOGS / "reward.json", {"accepted": accepted,
                                    "speedup": result["performance"]["speedup"] if accepted else 0})
    finally:
        if host_uid != 0:
            for path in LOGS.iterdir():
                info = path.lstat()
                if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    os.chown(path, host_uid, host_gid, follow_symlinks=False)
            os.chown(LOGS, host_uid, host_gid)


if __name__ == "__main__":
    main()
