"""Development tools for the single-GPU Qwen3-VL task."""
import argparse
import json
from pathlib import Path
import socket
import subprocess

HERE = Path(__file__).resolve().parent
REFERENCE = HERE.parent / "targets/reference"
DEVELOPMENT = Path("/assets/development")
PRIVATE = Path("/opt/researchboost/private")
PYTHON = "/usr/local/bin/python3"


def worker(mode, tree, data, out, seed, identity=None):
    if out.exists():
        raise FileExistsError(out)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(out.parent),
           "RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0",
           "MASTER_ADDR": "127.0.0.1", "MASTER_PORT": port, "OMP_NUM_THREADS": "2",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false",
           "NVIDIA_TF32_OVERRIDE": "0", "LD_LIBRARY_PATH": "/driver", "NCCL_SOCKET_IFNAME": "lo"}
    if mode == "record":
        env["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    cmd = [PYTHON, "-I", "-B", str(HERE / "worker.py"), mode,
           "--tree", str(tree), "--data", str(data), "--out", str(out), "--seed", str(seed)]
    identity = identity or {}
    result = subprocess.run(cmd, env=env, cwd=out.parent, timeout=1000, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, **identity)
    if result.returncode or any(s in result.stdout for s in ("Failed to fetch sample", "RecompileLimit", "skipping cudagraphs")):
        raise RuntimeError(f"{mode} worker failed: {result.stdout[-3000:]}")
    path = out / "result.json"
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 2_000_000:
        raise RuntimeError("Invalid worker result")
    return json.loads(path.read_text())


def exact_difference(candidate, reference):
    return [key for key in ("updates", "data", "lr") if candidate[key] != reference[key]] + (
        ["state.layout"] if candidate["state"]["layout"] != reference["state"]["layout"] else [])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    children = parser.add_subparsers(dest="cmd", required=True)
    for name in ("record", "trajectory", "time", "check"):
        sub = children.add_parser(name)
        sub.add_argument("--tree", type=Path, default=REFERENCE)
        sub.add_argument("--out", required=True, type=Path)
        sub.add_argument("--seed", type=int, default=42)
        if name == "check":
            sub.add_argument("--final", action="store_true")
    compare = children.add_parser("compare")
    compare.add_argument("reference", type=Path)
    compare.add_argument("candidate", type=Path)
    args = parser.parse_args()
    if args.cmd == "compare":
        candidate, reference = (json.loads(p.read_text()) for p in (args.candidate, args.reference))
        keys = exact_difference(candidate, reference)
        bitwise = not keys and candidate["state"]["hash"] == reference["state"]["hash"] and candidate["loss"] == reference["loss"]
        print(json.dumps({"structural_differences": keys, "bitwise": bitwise}))
        return int(not bitwise)
    if args.cmd == "check":
        if args.final:
            parser.error("Harbor runs final verification through its verifier entrypoint")
        args.cmd = "record"
    args.out = args.out.resolve()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    result = worker(args.cmd, args.tree.resolve(), DEVELOPMENT, args.out, args.seed)
    print(json.dumps({key: value for key, value in result.items() if key not in {"data", "lr"}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
