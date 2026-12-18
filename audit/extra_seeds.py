"""Additional diagnostics on ALL remaining calibration seeds, outside Harbor timing."""
import json
from pathlib import Path
import sys

sys.path.insert(0, "/tests")
from verify import PACK, copy_source, sandbox, trajectory_gate, write

pack = json.loads(PACK.read_text())
with sandbox() as (root, evaluate):
    tree = root / "candidate"
    tree.mkdir(mode=0o755)
    tree.chmod(0o755)
    source, digest = copy_source(Path("/candidate"), tree)
    records = []

    def observe(mode, tree, seed):
        row = evaluate(mode, tree, seed)
        records.append(row)
        return row

    checks = []
    for index in range(2, len(pack["seeds"])):
        gate = trajectory_gate(tree, observe, pack, index)
        checks.append(gate)
        print(index, gate["status"], gate.get("max_z"), flush=True)
        write(Path("/out/extra.json"), {"source_sha256": source, "source_digest": digest,
                                       "records": records, "checks": checks})
