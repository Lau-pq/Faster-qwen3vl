"""Build the frozen reference pack in a verifier-only preparation container."""
import json
import math
import os
from pathlib import Path
from statistics import fmean, stdev
import sys
import tempfile


# Student t tail calculation from the vetkit calibration.
def _betacf(a, b, x):
    """Continued fraction of the regularized incomplete beta function (Numerical Recipes 6.4)."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 400):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((qam + m2) * (a + m2)), -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / (c if abs(c) > tiny else tiny)
            h *= d * c
        if abs(d * c - 1.0) < 1e-14:
            break
    return h


def t_two_sided(t, nu):
    """P(|T| > t) for Student's t with nu degrees of freedom (regularized incomplete beta)."""
    x = nu / (nu + t * t)
    a, b = nu / 2.0, 0.5
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def estimate(groups, key):
    means = [fmean(row[key] for row in group) for group in groups]
    within = sum(
        (row[key] - center) ** 2
        for group, center in zip(groups, means)
        for row in group
    )
    return means, math.sqrt(within / sum(len(group) - 1 for group in groups))


def standardized(value, center, scale):
    return abs(value - center) / scale if scale else (0 if value == center else None)


def fit_reference_noise(groups):
    if len(groups) != 6 or any(len(group) != 3 for group in groups):
        raise ValueError("Expected six reference seeds with three trajectories each")
    keys = list(groups[0][0])
    if not keys or any(set(row) != set(keys) for group in groups for row in group):
        raise ValueError("Reference endpoint schemas differ")
    if any(not math.isfinite(value) for group in groups for row in group for value in row.values()):
        raise ValueError("Reference endpoints must be finite")
    dof = sum(len(group) - 1 for group in groups)
    lo, hi = 0.01, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if t_two_sided(mid, dof) > 0.01 / len(keys):
            lo = mid
        else:
            hi = mid

    endpoints = {}
    for key in keys:
        means, within = estimate(groups, key)
        endpoints[key] = {
            "within_seed_sd": within,
            "between_seed_means_sd": stdev(means),
            "old_single_replay_seed_sd": stdev(group[0][key] for group in groups),
            "per_seed_sd": [stdev(row[key] for row in group) for group in groups],
            "reference_mean": means[0],
            "predictive_scale": within * math.sqrt(1 + 1 / len(groups[0])),
        }

    cross_validation = []
    for seed, group in enumerate(groups):
        for repeat, row in enumerate(group):
            rest = [list(group) for group in groups]
            del rest[seed][repeat]
            values = {}
            for key in keys:
                means, within = estimate(rest, key)
                values[key] = standardized(row[key], means[seed], within * math.sqrt(1 + 1 / len(rest[seed])))
            cross_validation.append({"seed_index": seed, "repeat_index": repeat, "scores": values})

    record = {
        "method": "Pooled within-seed reference variance and seed-specific center; Student t with Bonferroni correction",
        "seeds": len(groups), "reference_replays_per_seed": 3, "degrees_of_freedom": dof,
        "family_false_reject_target": 0.01, "critical_t": hi,
        "reference_mean": [{k: fmean(row[k] for row in group) for k in keys} for group in groups],
        "predictive_scale": {k: v["predictive_scale"] for k, v in endpoints.items()},
        "endpoint_noise": endpoints, "reference_leave_one_out": cross_validation,
    }
    return record


def main():
    sys.path[:0] = ["/tests", "/opt/qwen-packages"]
    from verify import REFERENCE, calibrate, endpoints, exact_difference, sandbox

    os.umask(0o077)
    output = Path("/pack/baseline.json")
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    with tempfile.TemporaryDirectory(prefix="reference-", dir=output.parent) as directory:
        staged = Path(directory) / output.name
        with sandbox() as (_, evaluate):
            calibrate(evaluate, staged)
            pack = json.loads(staged.read_text())
            seeds = pack["seeds"]
            reference = pack["trajectories"]
            groups = [[endpoints(row)] for row in reference]
            for order in (range(len(seeds)), reversed(range(len(seeds)))):
                for index in order:
                    row = evaluate("trajectory", REFERENCE, seeds[index])
                    if exact_difference(row, reference[index]):
                        raise RuntimeError(f"Reference replay failed structural checks at seed index {index}")
                    groups[index].append(endpoints(row))
                    completed = sum(len(group) - 1 for group in groups)
                    print(f"Reference replay {completed}/{2 * len(seeds)} complete", flush=True)
        pack["same_seed_calibration"] = fit_reference_noise(groups)
        staged.write_text(json.dumps(pack, allow_nan=False) + "\n")
        staged.chmod(0o400)
        os.link(staged, output)


if __name__ == "__main__":
    main()
