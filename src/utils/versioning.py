"""Helpers that record WHICH code and WHICH data produced a result (reproducibility)."""
import hashlib
import os
import subprocess
from pathlib import Path

import yaml

from src.utils.config import PROJECT_ROOT


def _git(*args: str) -> str:
    try:
        out = subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except Exception:
        return "unknown"


def _read_git_head() -> str:
    """Read the current commit straight from the .git folder (works without the git program)."""
    git_dir = PROJECT_ROOT / ".git"
    try:
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head                                   # detached HEAD = commit hash
        ref = head.split(" ", 1)[1]
        ref_file = git_dir / ref
        if ref_file.exists():
            return ref_file.read_text(encoding="utf-8").strip()
        for line in (git_dir / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.endswith(" " + ref):
                return line.split(" ", 1)[0]
    except OSError:
        pass
    return "unknown"


def get_git_commit() -> str:
    """Full hash of the current Git commit. Inside Kubeflow pods (no .git) it comes from env GIT_COMMIT."""
    for candidate in (_git("rev-parse", "HEAD"), _read_git_head(), os.getenv("GIT_COMMIT", "unknown")):
        if candidate != "unknown":
            return candidate
    return "unknown"


def get_git_branch() -> str:
    branch = _git("rev-parse", "--abbrev-ref", "HEAD")
    return branch if branch != "unknown" else os.getenv("GIT_BRANCH", "unknown")


# Only these paths change model results. Generated files (reports/, docs/) are ignored here.
CODE_PATHS = ["src", "configs", "requirements.txt", "pyproject.toml"]


def is_git_dirty() -> bool:
    """True if code or config has uncommitted changes (the run would not be reproducible)."""
    status = _git("status", "--porcelain", "--untracked-files=no", "--", *CODE_PATHS)
    return status not in ("", "unknown")


def get_dvc_md5(dvc_file: str) -> str:
    """Read the md5 hash that DVC stored for a tracked folder, e.g. 'data/raw.dvc'."""
    path = PROJECT_ROOT / dvc_file
    if not path.exists():
        # inside containers the hash is passed in, e.g. DVC_RAW_MD5 for data/raw.dvc
        env_name = "DVC_" + Path(dvc_file).stem.upper().replace(".", "_") + "_MD5"
        return os.getenv(env_name, "not-tracked")
    with open(path, "r", encoding="utf-8") as f:
        meta = yaml.safe_load(f)
    try:
        return str(meta["outs"][0]["md5"])
    except (KeyError, IndexError, TypeError):
        return "unknown"


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Content hash of a file: identical data always gives an identical hash."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def version_tags() -> dict:
    """All version information, ready to attach to an MLflow run as tags."""
    return {
        "git_commit": get_git_commit(),
        "git_branch": get_git_branch(),
        "git_dirty": str(is_git_dirty()),
        "dvc_raw_md5": get_dvc_md5("data/raw.dvc"),
        "dvc_lock_md5": dvc_lock_hash(),
        # set by the Kubeflow pipeline: content hash of the exact raw file the run used
        "raw_data_sha256": os.getenv("RAW_DATA_SHA256", "n/a"),
        "orchestrator": os.getenv("AQ_ORCHESTRATOR", "manual"),
    }


def dvc_lock_hash() -> str:
    """Short hash of dvc.lock = exact versions of every pipeline stage's inputs and outputs."""
    path = PROJECT_ROOT / "dvc.lock"
    return file_sha256(path)[:16] if path.exists() else os.getenv("DVC_LOCK_HASH", "no-dvc-lock")
