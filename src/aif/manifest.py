"""Run identity: every real run, resume, decided step and the final test is bound to one manifest."""

import hashlib
import json
import re
import sys
from datetime import date, datetime, timezone
from importlib import metadata
from pathlib import Path

from . import ladder, tune


class ManifestMismatch(RuntimeError):
    """The code, configuration, data or environment differs from the one that produced the results."""


class DirtyTree(RuntimeError):
    """Real runs need committed code."""


# Files whose content determines results (code, configuration, pins); the data is covered by its SHA-256.
SOURCE_GLOBS = ("src/**/*.py", "run.py", "requirements.txt", "configs/**/*.yaml", "scripts/null_far.py")
BINDING = ("code_commit", "source_hash", "protocol_hash", "data_sha256", "python", "numpy", "pandas", "torch")


def source_hash(root: Path = tune.CODE_ROOT) -> str:
    """SHA-256 over the result-relevant files (path and content, line endings normalised)."""
    digest = hashlib.sha256()
    files = sorted({path for pattern in SOURCE_GLOBS for path in root.glob(pattern) if path.is_file()})
    for path in files:
        data = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0" + data + b"\0")
    return digest.hexdigest()


def code_commit(root: Path = tune.CODE_ROOT) -> str:
    """Last commit that changed result-relevant paths ("no-git" without git)."""
    try:
        commit = tune._git(["log", "-1", "--format=%H", "--", *tune.RESULT_CODE], root).strip()
        return commit or "no-git"
    except (OSError, tune.subprocess.SubprocessError):
        return "no-git"


def _version(name):
    try:
        return metadata.version(name).split("+")[0]
    except metadata.PackageNotFoundError:
        return "not installed"


def current() -> dict:
    """The binding fields of the current checkout and environment, and their id."""
    p = ladder.protocol()
    fields = dict(code_commit=code_commit(), source_hash=source_hash(),
                  protocol_hash=tune.protocol_hash(ladder.protocol_path()),
                  data_sha256=p["data"]["sha256"], python=".".join(map(str, sys.version_info[:3])),
                  numpy=_version("numpy"), pandas=_version("pandas"), torch=_version("torch"))
    return dict(fields, manifest_id=identity(fields))


def identity(fields: dict) -> str:
    return hashlib.sha256(json.dumps({k: fields[k] for k in BINDING}, sort_keys=True).encode()).hexdigest()


def path() -> Path:
    return ladder.results_root() / "manifest.json"


def _amended(manifest_id: str) -> bool:
    doc = (ladder.ROOT / "docs/DECISIONS.md").read_text(encoding="utf-8")
    section = re.search(r"^## Protocol amendments\s*$\n(.*?)(?=^#{1,2} |\Z)", doc, re.M | re.S)
    for line in section.group(1).splitlines() if section else []:
        stamp = re.search(r"\b\d{4}-\d{2}-\d{2}\b", line)
        if stamp and manifest_id[:12] in line:
            try:
                date.fromisoformat(stamp.group())
                return True
            except ValueError:
                pass
    return False


def existing_results() -> list[str]:
    """Every real result file (anything under results/ except results/dryrun/ and the manifest itself)."""
    results = ladder.results_root()
    found = [f for f in sorted(results.rglob("*")) if f.is_file()
             and f.relative_to(results).parts[0] != "dryrun"
             and f.relative_to(results).as_posix() not in ("manifest.json", "manifest.json.tmp")]
    return [f.relative_to(ladder.ROOT).as_posix() for f in found]


def gate() -> dict:
    """Everything a real run needs before it writes a result: the approved protocol hash, committed code
    and a matching manifest (the same checks for run.py and for direct calls)."""
    tune.check_protocol_guard()
    require_clean()
    return check()


def require_clean() -> dict:
    """Refuse a real run unless the result-relevant code is committed (git_dirty is False)."""
    stamp = tune.git_stamp()
    if stamp["git_dirty"] is not False:
        raise DirtyTree("Real runs need a git checkout with committed code: git_dirty is "
                        f"{stamp['git_dirty']!r} for {', '.join(tune.RESULT_CODE)}. Commit (or stash) first; "
                        "dry runs (--dry-run, --rehearse) do not need this.")
    return stamp


def check() -> dict:
    """Bind real results to the manifest: write it on the first real run, refuse a different one later.

    A changed manifest is accepted only after a dated "Protocol amendments" entry in docs/DECISIONS.md
    names its first 12 characters; the old manifest is kept in ``history``.
    """
    now = current()
    file = path()
    if not file.exists():
        unbound = existing_results()
        if unbound and not _amended(now["manifest_id"]):
            raise ManifestMismatch(
                f"{file} is missing but real results exist ({', '.join(unbound[:3])}"
                f"{', ...' if len(unbound) > 3 else ''}): they cannot be bound to the current code silently. "
                f"Restore the manifest from git, or record a dated Protocol amendments entry containing "
                f"{now['manifest_id'][:12]} in docs/DECISIONS.md.")
        file.parent.mkdir(parents=True, exist_ok=True)
        record = dict(now, created=datetime.now(timezone.utc).isoformat(), history=[])
        _write(file, record)
        return record
    record = json.loads(file.read_text(encoding="utf-8"))
    if record.get("manifest_id") == now["manifest_id"]:
        return record
    changed = [k for k in BINDING if record.get(k) != now[k]]
    if not _amended(now["manifest_id"]):
        raise ManifestMismatch(
            f"The results in {file.parent} were produced under manifest {str(record.get('manifest_id'))[:12]}; "
            f"the current one is {now['manifest_id'][:12]} (changed: {', '.join(changed)}). Record a dated "
            f"Protocol amendments entry containing {now['manifest_id'][:12]} in docs/DECISIONS.md before continuing.")
    previous = {k: v for k, v in record.items() if k != "history"}
    updated = dict(now, created=record.get("created"), history=[*record.get("history", []), previous])
    _write(file, updated)
    return updated


def _write(file: Path, record: dict) -> None:
    tmp = file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    tmp.replace(file)
