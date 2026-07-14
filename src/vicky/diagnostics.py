from __future__ import annotations

import json
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def bytes_to_mib(num_bytes: int) -> float:
    return float(num_bytes) / (1024.0 * 1024.0)


def append_jsonl(path: Path, event: str, **payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"ts": utc_now_iso(), "event": event, **payload}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")


@contextmanager
def timed_jsonl(path: Path, event: str, **payload: Any) -> Iterator[dict[str, float]]:
    start = time.perf_counter()
    out: dict[str, float] = {}
    try:
        yield out
    finally:
        duration_s = time.perf_counter() - start
        append_jsonl(path, event, duration_s=duration_s, **payload, **out)
