"""corpus/corpus.lock.json: content hashes that pin what corpus.yaml produces.

The lock is committed. A rebuild on any machine must reproduce the same encoded matrices,
the same splits and the same golden rows; if it doesn't, the build stops instead of silently
studying a different corpus.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class LockMismatchError(RuntimeError):
    pass


def _diff(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    keys = sorted(set(old) | set(new))
    return [
        f"{k}: locked {old.get(k)!r}, built {new.get(k)!r}"
        for k in keys
        if old.get(k) != new.get(k)
    ]


def check_and_update(
    path: Path, section: str, name: str, entry: dict[str, Any], update: bool
) -> str:
    """Compare ``entry`` with the locked one. Returns "added", "matched" or "updated"."""
    lock: dict[str, Any] = json.loads(path.read_text()) if path.exists() else {}
    locked = lock.setdefault(section, {}).get(name)
    if locked == entry:
        return "matched"
    if locked is not None and not update:
        details = "\n  ".join(_diff(locked, entry))
        raise LockMismatchError(
            f"{section}/{name} differs from {path}:\n  {details}\n"
            "Rerun with --update-lock if the change is intended."
        )
    lock[section][name] = entry
    lock[section] = dict(sorted(lock[section].items()))
    path.write_text(json.dumps(dict(sorted(lock.items())), indent=2) + "\n")
    return "updated" if locked is not None else "added"
