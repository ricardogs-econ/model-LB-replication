"""Checkpoints for resumable runs: a long run of the package resumes after a power cut or a
shutdown, with the same command, from the units it has finished.

A work folder holds a FINGERPRINT file and one JSON file per finished unit, each with
the fingerprint inside; a unit is read back only if both equal the current fingerprint,
and a file that cannot be read is computed again. Files are written to a temporary file
of their own (process id), flushed, synced and renamed. JSON keeps every float exactly,
so a resumed run writes the same outputs as an uninterrupted one.

fingerprint(module, functions, parameters, files): the sha256 (16 hex) of the files, of
the source of the named functions of the module, of the repr of the named parameters,
and of the numpy, scipy and numba versions.
"""
import hashlib
import inspect
import json
import os


def fingerprint(module, functions, parameters, files):
    import numba
    import numpy
    import scipy
    h = hashlib.sha256()
    for path in files:
        with open(path, "rb") as fh:
            h.update(hashlib.sha256(fh.read()).digest())
    for f in functions:
        h.update(inspect.getsource(getattr(module, f)).encode())
    h.update(json.dumps({k: repr(getattr(module, k)) for k in parameters},
                        sort_keys=True).encode())
    h.update(f"numpy {numpy.__version__} scipy {scipy.__version__} "
             f"numba {numba.__version__}".encode())
    return h.hexdigest()[:16]


def _sync_write(path, data):
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class Work:
    """A checkpoint folder for one fingerprint."""

    def __init__(self, folder, fp):
        os.makedirs(folder, exist_ok=True)
        marker = os.path.join(folder, "FINGERPRINT")
        if os.path.exists(marker):
            with open(marker, encoding="utf-8") as fh:
                have = fh.read().strip()
            if have != fp:
                raise SystemExit(f"{folder} holds checkpoints of fingerprint {have}, not "
                                 f"{fp}: use another work folder")
        else:
            _sync_write(marker, (fp + "\n").encode())
        self.folder, self.fp = folder, fp

    def path(self, name):
        return os.path.join(self.folder, name + ".json")

    def load(self, name):
        """The stored data, or None (absent, unreadable or of another fingerprint)."""
        p = self.path(name)
        if not os.path.exists(p):
            return None
        try:
            with open(p, encoding="utf-8") as fh:
                got = json.load(fh)
            if got.get("fingerprint") == self.fp:
                return got["data"]
        except Exception:  # a damaged file is computed again
            pass
        print(f"[resume] unusable checkpoint, computed again: {p}", flush=True)
        return None

    def save(self, name, data):
        _sync_write(self.path(name),
                    json.dumps({"fingerprint": self.fp, "data": data}).encode())
