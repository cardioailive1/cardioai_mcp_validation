"""Create-only, MCP-private provenance for an existing Phase 2 audit snapshot.

The first snapshot was saved before its exact source-code revision was
recorded. This records the *verification* revision and hashes of the
unchanged local files, never falsely claims the original creation revision.
No patient-level data, report text, identifiers or outcome counts enter the
provenance JSON; hashes and the JSON stay in the approved Mayo MCP directory.

Writes ONLY a new, mode-0600 sidecar file inside that existing directory.
No BigQuery writes, no references, no approval, no clinical scoring.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import pandas as pd

PROVENANCE_FILE = "engineering_checkpoint_provenance.json"
_FILES = (
    "manifest.parquet",
    "audit_preview.csv",
    "patient_day_mapping.parquet",
    "metadata.json",
)
# The fork and upstream/source repository intentionally use different branch names.
# Record the actual checkout rather than rewriting its identity to the fork name.
_ALLOWED_BRANCHES = frozenset({
    "validation/echo-wm-mcp",
    "echo-wm-mcp",
})


def _digests(folder: Path) -> dict[str, str]:
    result = {}
    for name in _FILES:
        path = folder / name
        if not path.is_file() or path.is_symlink():
            raise ValueError("Audit snapshot missing a regular input file")
        h = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                h.update(block)
        result[name] = h.hexdigest()
    return result


def _repo_state(repo_dir: Path) -> tuple[str, str]:
    def run(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(repo_dir), *args],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()

    sha = run("rev-parse", "HEAD")
    branch = run("symbolic-ref", "--short", "HEAD")
    if branch not in _ALLOWED_BRANCHES or not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(
            "Expected checked-out echo-wm-mcp (upstream) or "
            "validation/echo-wm-mcp (fork) branch and full SHA"
        )
    # An uncommitted tracked code change could invalidate the revision claim.
    if run("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Tracked source files have uncommitted changes")
    return sha, branch


def inspect_snapshot_provenance(folder: str | Path) -> str:
    """Read-only: report whether a recorded verification still matches files.

    Any mismatch raises; no silent trust of stale or edited artifacts.
    """
    folder = Path(folder)
    p = folder / PROVENANCE_FILE
    if not p.exists():
        return "NOT_RECORDED_IN_EXISTING_SNAPSHOT"
    if p.is_symlink() or not p.is_file():
        raise ValueError("Invalid provenance file")
    meta = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or (
        meta.get("kind") != "ECHO_PHASE2_ENGINEERING_SNAPSHOT_VERIFICATION"
        or meta.get("creation_code_commit") is not None
        or meta.get("git_branch") not in _ALLOWED_BRANCHES
        or not re.fullmatch(r"[0-9a-f]{40}", str(meta.get("verification_code_commit", "")))
        or meta.get("clinical_reference_approved") is not False
        or meta.get("scoring_authorized") is not False
    ):
        raise ValueError("Unexpected audit provenance claims")
    if meta.get("sha256") != _digests(folder):
        raise ValueError("Audit snapshot differs from saved verification hashes")
    return "VERIFICATION_REVISION_RECORDED_NOT_CREATION"


def record_verified_snapshot_provenance(
    folder: str | Path,
    checks: pd.DataFrame,
    *,
    repo_dir: str | Path | None = None,
) -> str:
    """Record verification commit only after an actual CHECK_OK preflight.

    Never modifies the four data/metadata files. Repeated calls are read-only
    when sidecar exists. No model use or clinical authorization is implied.
    """
    folder = Path(folder)
    if not folder.is_dir() or folder.is_symlink():
        raise ValueError("Use an existing, approved private MCP directory")
    if (not {"check", "status"}.issubset(checks)
            or checks["check"].duplicated().any()):
        raise ValueError("Expected non-image checkpoint status frame")
    statuses = checks.set_index("check")["status"]
    for name in (
        "provisional_patient_day_integrity",
        "saved_audit_snapshot_alignment",
        "current_parser_vs_snapshot",
    ):
        if statuses.get(name) != "CHECK_OK":
            raise ValueError("Audit verification did not pass every integrity check")
    if statuses.get("clinical_scoring") != "NOT_AUTHORIZED":
        raise ValueError("No clinical scoring authorization can be inferred")

    existing = folder / PROVENANCE_FILE
    if existing.exists() or existing.is_symlink():
        return inspect_snapshot_provenance(folder)
    code_root = Path(repo_dir) if repo_dir is not None else Path(__file__).resolve().parents[1]
    sha, branch = _repo_state(code_root)
    record = {
        "kind": "ECHO_PHASE2_ENGINEERING_SNAPSHOT_VERIFICATION",
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": branch,
        "verification_code_commit": sha,
        "creation_code_commit": None,
        "creation_commit_status": "UNKNOWN_NOT_RECORDED_AT_CREATION",
        "sha256": _digests(folder),
        "clinical_reference_approved": False,
        "scoring_authorized": False,
    }
    # Exclusive creation is deliberate: never overwrite previous provenance.
    fd = os.open(str(existing), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        existing.unlink(missing_ok=True)
        raise
    return inspect_snapshot_provenance(folder)
