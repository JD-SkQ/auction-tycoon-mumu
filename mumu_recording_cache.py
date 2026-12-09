"""Reuse computations whose recording files and readers are unchanged."""

from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def source_stamp(paths):
    stamp = []
    for path in paths:
        try:
            metadata = path.stat()
            identity = (metadata.st_size, metadata.st_mtime_ns, metadata.st_ctime_ns)
        except OSError:
            identity = ()
        stamp.append([str(path.absolute()), *identity])
    return stamp


class RecordingCache:
    def __init__(self, path: Path, readers, *, context=()):
        self.path = path
        self.signature = json.dumps({
            "readers": [sha256(Path(reader).read_bytes()).hexdigest() for reader in readers],
            "context": context,
        }, sort_keys=True)
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = None
        self.entries = saved["entries"] if (isinstance(saved, dict) and saved.get("signature") == self.signature
                                            and isinstance(saved.get("entries"), dict)) else {}
        self.dirty = False

    def get(self, key, stamp):
        entry = self.entries.get(key)
        return entry.get("value") if isinstance(entry, dict) and entry.get("stamp") == stamp else None

    def put(self, key, stamp, value) -> None:
        self.entries[key] = {"stamp": stamp, "value": value}
        self.dirty = True

    def flush(self) -> None:
        if not self.dirty:
            return
        pending = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.path.parent, prefix=self.path.name,
                                    suffix=".tmp", delete=False) as stream:
                pending = Path(stream.name)
                json.dump({"signature": self.signature, "entries": self.entries}, stream, ensure_ascii=False,
                          separators=(",", ":"))
            os.replace(pending, self.path)
        except OSError:
            # A locked or read-only cache never prevents the normal result from being used.
            if pending is not None:
                try:
                    pending.unlink(missing_ok=True)
                except OSError:
                    pass
        else:
            self.dirty = False
