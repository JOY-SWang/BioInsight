"""A frozen snapshot of what the literature databases returned.

Retrieval dominates a run: on a 114-pathway disease the per-pathway PubMed and
Semantic Scholar queries took 47 of the first 60 minutes, and none of it depends
on anything the pipeline decides afterwards. The same queries are then reissued
in full by every configuration that varies only the gate -- the G1 ablation runs
five, so four fifths of that time buys nothing.

What this module changes, and what it costs:

* **Reuse.** A query is stored under its own parameters, so the second run of the
  same query is a file read. Keying on the query rather than on the disease means
  two runs that ask the same question share the answer even when they arrive at
  it differently.
* **Reproducibility.** Two runs over a cached corpus see the same literature. For
  an ablation this is the point: without it, two arms could differ because PubMed
  gained a paper between them, and that difference would be read as an effect of
  the invariant under test.
* **Currency, given up deliberately.** A cached run does not see anything
  published since the entry was written. Every entry therefore records when it
  was fetched, and :func:`snapshot` reports the range, so the corpus date a paper
  reports is read out of the data instead of remembered by its authors.

Two rules the implementation exists to enforce:

1. **A failure is never cached.** The fetch callable is expected to raise on any
   transport or HTTP failure, and a raised exception writes nothing. Caching an
   empty result from a rate-limited endpoint would bake that outage into the
   corpus permanently -- and an outage that looks like "this query has no
   literature" is exactly the silent degradation the gate cannot see. An empty
   result that the database really returned *is* cached: "no papers match" is an
   answer.
2. **The key is the whole request.** Result limits and field lists are part of
   it, so a hit recorded for a narrower request can never be served to a wider
   one.

Off by an environment variable, so a run can be made to go to the network:

    BIOINSIGHT_RETRIEVAL_CACHE=off      # disable
    BIOINSIGHT_RETRIEVAL_CACHE=/path    # use this directory instead
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

_DEFAULT_DIR = Path(__file__).resolve().parents[2] / ".cache_retrieval"
_OFF_VALUES = {"off", "0", "false", "no", ""}

# Counted for the run summary: how much of the corpus came off disk.
_stats = {"hits": 0, "misses": 0, "stores": 0}


def directory():
    """Where entries live, or None when caching is off."""
    configured = os.environ.get("BIOINSIGHT_RETRIEVAL_CACHE")
    if configured is not None and configured.strip().lower() in _OFF_VALUES:
        return None
    return Path(configured) if configured else _DEFAULT_DIR


def enabled():
    return directory() is not None


def _path(source, key):
    """One file per request, named by a digest of the request itself."""
    payload = json.dumps({"source": source, "key": key},
                         sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
    safe_source = "".join(c if c.isalnum() else "_" for c in str(source))
    return directory() / safe_source / f"{digest}.json"


def _read(path):
    try:
        with open(path) as handle:
            entry = json.load(handle)
    except (OSError, ValueError):
        # A truncated or unreadable entry is a miss, not a failure: a run killed
        # mid-write must not poison every later run of the same query.
        return None
    return entry if isinstance(entry, dict) and "results" in entry else None


def _write(path, source, key, results):
    """Write atomically, so an interrupted run leaves no half-written entry."""
    path.parent.mkdir(parents=True, exist_ok=True)
    entry = {
        "source": source,
        "key": key,
        # The corpus date, per entry. Read by snapshot() rather than recorded by
        # hand anywhere.
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "results": results,
    }
    handle = tempfile.NamedTemporaryFile(
        "w", dir=path.parent, prefix=path.stem, suffix=".tmp", delete=False)
    try:
        with handle:
            json.dump(entry, handle, default=str)
        os.replace(handle.name, path)
    except OSError:
        try:
            os.unlink(handle.name)
        except OSError:
            pass
        raise


def cached(source, key, fetch):
    """Return the stored answer for this request, or fetch it and store it.

    ``fetch`` must raise on failure. Anything it returns is treated as the
    database's answer and stored -- including an empty one, which is a real
    answer -- while anything it raises propagates untouched and stores nothing.
    """
    if not enabled():
        return fetch()

    path = _path(source, key)
    entry = _read(path)
    if entry is not None:
        _stats["hits"] += 1
        return entry["results"]

    _stats["misses"] += 1
    results = fetch()          # raises -> nothing below runs, nothing is stored
    try:
        _write(path, source, key, results)
        _stats["stores"] += 1
    except OSError as exc:
        # A cache that cannot be written must not stop a run that already has
        # its answer.
        print(f"Warning: could not cache {source} query: {exc}")
    return results


def stats():
    """Hits, misses and stores since the process started."""
    total = _stats["hits"] + _stats["misses"]
    return dict(_stats,
                requests=total,
                hit_rate=round(_stats["hits"] / total, 4) if total else None)


def snapshot():
    """What corpus this cache is, for the run record.

    ``earliest`` and ``latest`` are the fetch times of the oldest and newest
    entries: the window the literature in a cached run was drawn from. Reported
    from the entries themselves so a paper quoting a corpus date cannot quote one
    the data does not support.
    """
    root = directory()
    if root is None:
        return {"enabled": False}
    if not root.exists():
        return {"enabled": True, "directory": str(root), "entries": 0}

    by_source, times = {}, []
    for path in root.glob("*/*.json"):
        entry = _read(path)
        if entry is None:
            continue
        source = str(entry.get("source") or path.parent.name)
        by_source[source] = by_source.get(source, 0) + 1
        when = entry.get("retrieved_at")
        if when:
            times.append(str(when))
    return {
        "enabled": True,
        "directory": str(root),
        "entries": sum(by_source.values()),
        "by_source": dict(sorted(by_source.items())),
        "earliest": min(times) if times else None,
        "latest": max(times) if times else None,
    }
