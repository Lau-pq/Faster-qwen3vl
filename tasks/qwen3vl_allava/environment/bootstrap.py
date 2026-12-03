"""Check required mounts before reporting Harbor readiness."""
from pathlib import Path
import pwd
import stat

for path in ("/opt/qwen-packages/torch", "/assets/Qwen3-VL-2B-Instruct/model.safetensors",
             "/assets/development/annotations.json", "/opt/researchboost/private/data/annotations.json"):
    if not Path(path).exists():
        raise FileNotFoundError(path)

if Path("/opt/researchboost/private").stat().st_mode & (stat.S_IROTH | stat.S_IXOTH):
    raise PermissionError("The verifier pack must not be readable by the agent")
if Path("/opt/researchboost/private").stat().st_gid != pwd.getpwnam("grader").pw_gid:
    raise PermissionError("Unexpected verifier pack group")
