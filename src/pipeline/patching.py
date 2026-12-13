"""Apply a patch to an extracted code copy of an external repo, and fail when it did not land.

The copies live under data/, inside this repo's work tree. Without a ceiling, git finds this repo, and git 2.25 (the
Virtual Wall) then skips every file of the patch ("Skipped patch ...") yet exits 0. GIT_CEILING_DIRECTORIES stops
the search at the copy, so git apply works on it like patch(1). The reverse check afterwards catches any other silent
skip.
"""
import os
import subprocess
from pathlib import Path


def apply_patch(target, patch):
    target = Path(target)
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(target.resolve().parent)}
    subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch)], cwd=target, env=env, check=True)
    check = subprocess.run(["git", "apply", "--reverse", "--check", "--whitespace=nowarn", str(patch)], cwd=target,
                           env=env, capture_output=True, text=True)
    if check.returncode != 0:
        raise RuntimeError(f"{Path(patch).name} did not apply to {target}: {check.stderr.strip()}")
