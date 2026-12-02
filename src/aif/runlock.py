"""Single-writer process lock: two runs never write the same results at the same time."""

import json
import os
import sys
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import psutil

GRACE_SECONDS = 5  # an unreadable lock this young may still be being written by another start


class LockHeld(RuntimeError):
    """Another live run holds the lock."""


def _create_time(pid):
    """Process start time, None if the process does not exist, "unknown" if it cannot be queried."""
    try:
        return psutil.Process(pid).create_time()
    except psutil.NoSuchProcess:
        return None
    except psutil.Error:
        return "unknown"


def _holder(path):
    """(record, live) of an existing lock file. A dead pid or a different start time is stale."""
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        pid, created = int(record["pid"]), float(record["create_time"])
    except FileNotFoundError:
        return None, False
    except (OSError, ValueError, KeyError, TypeError):
        try:
            young = time.time() - path.stat().st_mtime < GRACE_SECONDS
        except OSError:
            young = False
        return {"pid": "unknown", "command": "another start in progress"}, young
    actual = _create_time(pid)
    live = actual == "unknown" or (actual is not None and abs(actual - created) < 0.01)
    return record, live


@contextmanager
def hold(path, command):
    """Hold `path` (for example .run/run.lock) for the duration of the block; always released."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    me = os.getpid()
    record = dict(pid=me, create_time=psutil.Process(me).create_time(), command=command,
                  started=datetime.now(timezone.utc).isoformat())
    for _ in range(3):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            holder, live = _holder(path)
            if live:
                raise LockHeld(f"Another run holds {path}: pid {holder.get('pid')} "
                               f"({holder.get('command', '?')}, started {holder.get('started', '?')}). "
                               "Wait for it to finish or stop it (scripts/run.ps1 -Stop).") from None
            if holder is not None:
                print(f"Removing stale run lock {path} (pid {holder.get('pid')} is no longer running).",
                      file=sys.stderr)
                path.unlink(missing_ok=True)
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(record, stream)
        break
    else:
        raise LockHeld(f"Could not acquire {path}; another run keeps recreating it.")
    try:
        yield record
    finally:
        try:
            if json.loads(path.read_text(encoding="utf-8")).get("pid") == me:
                path.unlink()
        except (OSError, ValueError):
            pass
