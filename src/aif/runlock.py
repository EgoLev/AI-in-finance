"""Single-writer process lock: two runs never write the same results at the same time.

The lock is an operating-system lock on the stable file .run/run.lock (msvcrt.locking on Windows,
fcntl.flock elsewhere), held through an open file descriptor for the whole run. The operating
system releases it when the process ends, also after a crash or taskkill, so there is no stale-lock
logic and the file is never deleted. The JSON content (pid, command, started) only names the holder
in the refusal message; it does not decide anything.
"""

import json
import os
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

if sys.platform == "win32":
    import msvcrt

    # Windows byte-range locks are mandatory: lock one byte far beyond the JSON content, so that a
    # refused start can still read who holds the lock.
    _LOCK_OFFSET = 1 << 30

    def _lock(fd):
        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)  # OSError if another handle holds it

    def _unlock(fd):
        os.lseek(fd, _LOCK_OFFSET, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(fd):
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)  # OSError if another open file holds it

    def _unlock(fd):
        fcntl.flock(fd, fcntl.LOCK_UN)


class LockHeld(RuntimeError):
    """Another live run holds the lock."""


def _refusal(path):
    """LockHeld naming the holder when its metadata is readable (best effort)."""
    try:
        record = json.loads(Path(path).read_text(encoding="utf-8"))
        holder = (f"pid {record['pid']} ({record.get('command', '?')}, "
                  f"started {record.get('started', '?')})")
    except (OSError, ValueError, KeyError, TypeError):
        holder = "a process whose details are not readable yet (it may be starting)"
    return LockHeld(f"Another run holds {path}: {holder}. "
                    "Wait for it to finish or stop it (scripts/run.ps1 -Stop).")


@contextmanager
def hold(path, command):
    """Hold the OS lock on `path` (for example .run/run.lock) for the block; always released."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o644)
    try:
        try:
            _lock(fd)
        except OSError:
            raise _refusal(path) from None
        try:
            record = dict(pid=os.getpid(), command=command, started=datetime.now(timezone.utc).isoformat())
            os.ftruncate(fd, 0)
            os.lseek(fd, 0, os.SEEK_SET)
            os.write(fd, json.dumps(record).encode("utf-8"))
            yield record
        finally:
            try:
                os.ftruncate(fd, 0)  # still locked: a later refusal never names a finished run
            except OSError:
                pass
            try:
                _unlock(fd)
            except OSError:
                pass  # closing the descriptor below releases it as well
    finally:
        os.close(fd)
