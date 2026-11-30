"""Opt-in node-local admission for a synchronous checkpoint writer."""

import os
import stat
from pathlib import Path
from time import monotonic, sleep


def node_writer_lock(tmpdir, rank):
    """Map a runner-owned rank TMPDIR to a shared inode on the same node."""
    tmp = Path(tmpdir)
    if (tmp.name != "tmp" or tmp.parent.name != f"cache-{rank}"
            or not tmp.is_dir() or not tmp.resolve().is_relative_to("/dev/shm")):
        raise ValueError("expected a node-local rank checkpoint TMPDIR")
    # The phase directory is common to the four ranks on this node only.
    return tmp.parent.parent / ".checkpoint-writer.lock"


def run_with_writer_slot(path, write, *args, timeout=600.0):
    """Run one local writer at a time; release before any save collective."""
    import fcntl

    path = os.fspath(path)
    if not os.path.realpath(path).startswith("/dev/shm/"):
        raise ValueError("checkpoint writer lock must be on node-local scratch")
    fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("checkpoint writer lock must be a private regular file")
        deadline = monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                remaining = deadline - monotonic()
                if remaining <= 0:
                    raise TimeoutError("node-local checkpoint writer slot timed out")
                sleep(min(0.05, remaining))
        return write(*args)
    finally:
        # Leave the inode in place so waiters and late arrivals use the same lock.
        os.close(fd)
