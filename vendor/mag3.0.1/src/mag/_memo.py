"""In-process memoisation that cannot change a result.

Two things are remembered, both keyed by CONTENT rather than by name:

  * `content_of(det)`: the verified content hash of a detection table loaded by
    `cache.load`, together with the sha256 of the file's exact bytes (row order
    and every bit included), held against the table object by weak reference.
    A table that was not loaded and verified through the cache has no entry,
    and nothing downstream is memoised for it.
  * `remember(key, fn)`: the result of a deterministic, seeded description
    (field curve, stress test) for a key built from that content hash, the
    patient table's content hash and every argument. The sensitivity arm
    copies every checkpoint the detection cap did not bind, so on the primary
    checkpoint both arms ask for exactly the same computation; it is now done
    once. The stored result is deep-copied on the way out, so no caller can
    alter what another receives.

Nothing here persists beyond the process.
"""

from __future__ import annotations

import copy
import weakref

_CONTENT: list = []          # (weakref to table, content sha256)
_RESULTS: dict = {}
_HASH_OF_FILE: dict = {}     # file-bytes sha256 -> verified content hash


def register_content(det, sha: str) -> None:
    try:
        ref = weakref.ref(det)
    except TypeError:
        return
    _CONTENT[:] = [e for e in _CONTENT if e[0]() is not None and e[0]() is not det]
    _CONTENT.append((ref, str(sha)))


def content_of(det) -> str | None:
    for ref, sha in _CONTENT:
        if ref() is det:
            return sha
    return None


def remember(key, fn):
    if key is None:
        return fn()
    if key not in _RESULTS:
        _RESULTS[key] = fn()
    return copy.deepcopy(_RESULTS[key])


def file_hash_lookup(file_sha: str):
    return _HASH_OF_FILE.get(file_sha)


def file_hash_store(file_sha: str, content_sha: str) -> None:
    _HASH_OF_FILE[file_sha] = content_sha


def clear() -> None:
    _CONTENT.clear(); _RESULTS.clear(); _HASH_OF_FILE.clear()
