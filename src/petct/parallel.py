"""Parallel streaming run: N worker processes each download + compute one study at a time.

Why: the serial run is I/O bound (HF download, Drive copy) and single-threaded, so on an
8-CPU VM most cores idle. Workers do download -> compute -> raw copy; ONLY the parent
writes CSVs and the progress file, so there are no concurrent appends (E13 design note).
"""
from __future__ import annotations

import json  # progress file
import shutil  # raw copy / scratch cleanup
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait  # worker pool
from pathlib import Path

from petct import pipeline, stream
from petct.runlog import get_logger

log = get_logger(__name__, "parallel")
_ZF = None  # per-worker zip handle, opened once per process (connections are not fork-safe)


def _init_worker(repo: str) -> None:
    """Open the HF zips once in each worker process."""
    global _ZF
    _ZF = stream.open_hf_autopet(repo)


def _work(case: str, members: list[str], cfg: dict, scratch: str, raw_dest: str | None) -> tuple[str, dict]:
    """Download one study (3 retries, E12), compute its tables, copy raw, free scratch."""
    global _ZF
    sdir = Path(scratch) / case.replace(" ", "_")  # private scratch dir per case
    try:
        for attempt in range(3):
            try:
                paths = [Path(_ZF.extract(m, sdir)) for m in members]  # HTTP range GETs
                break
            except Exception as e:  # noqa: BLE001
                log.warning("Case %s download attempt %d failed: %r", case, attempt + 1, e)
                _ZF = stream.open_hf_autopet(cfg["source"]["hf_repo"])  # fresh connections
        else:
            raise RuntimeError(f"download failed 3x for {case}")
        tables = pipeline.compute_case(case, paths, cfg)
        if raw_dest:
            for p in paths:  # keep imagesTr/labelsTr-like layout on Drive for Tier 2
                dst = Path(raw_dest) / p.relative_to(sdir)
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
        return case, tables
    finally:
        shutil.rmtree(sdir, ignore_errors=True)  # never leave GBs on the VM disk


def run_parallel(cfg: dict, out: Path, workers: int, raw_dest: Path | None = None,
                 limit: int | None = None) -> int:
    """Process all not-yet-done studies with ``workers`` processes; returns number completed.

    Progress is checkpointed after every finished study (atomic rename), so a crash or
    disconnect loses at most the studies in flight.
    """
    zf = stream.open_hf_autopet(cfg["source"]["hf_repo"])
    cases = stream.group_cases(zf.namelist())
    prog = out / "stream_progress.json"
    done = set(json.loads(prog.read_text())) if prog.exists() else set()
    todo = [c for c in cases if c not in done][:limit]
    log.info("%d cases, %d done, %d to process with %d workers", len(cases), len(done), len(todo), workers)
    n_ok = 0
    with ProcessPoolExecutor(workers, initializer=_init_worker, initargs=(cfg["source"]["hf_repo"],)) as ex:
        it = iter(todo)
        pending = {ex.submit(_work, c, cases[c], cfg, cfg["vm"]["scratch"], str(raw_dest) if raw_dest else None)
                   for c in [next(it) for _ in range(min(workers * 2, len(todo)))]}  # 2 queued per worker
        while pending:
            finished, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in finished:
                try:
                    case, tables = fut.result()
                    for name, df in tables.items():  # parent is the only writer
                        pipeline._append(df, out / f"{name}.csv")
                    done.add(case); n_ok += 1
                    tmp = prog.with_suffix(".tmp"); tmp.write_text(json.dumps(sorted(done))); tmp.replace(prog)
                except Exception as e:  # noqa: BLE001 - one bad study must not stop the pool
                    log.error("Worker failed: %r", e)
                nxt = next(it, None)
                if nxt is not None:
                    pending.add(ex.submit(_work, nxt, cases[nxt], cfg, cfg["vm"]["scratch"],
                                          str(raw_dest) if raw_dest else None))
            if n_ok and n_ok % 25 == 0:
                log.info("Progress: %d done this run, %d total", n_ok, len(done))
    return n_ok
