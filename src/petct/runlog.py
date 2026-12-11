"""Logging and run-provenance helpers shared by every script.

Every run writes (a) a human log file and (b) one JSON line in logs/runs.jsonl
with git commit, seed, host and timing, so any number in a release can be traced
back to the exact code and settings that produced it.
"""
from __future__ import annotations

import json  # serialise provenance records
import logging  # standard library logger, no extra dependency
import platform  # host / python version for provenance
import subprocess  # read the current git commit
import time  # wall-clock timing of runs
from pathlib import Path  # path handling independent of OS

LOG_DIR = Path(__file__).resolve().parents[2] / "logs"  # repo/logs, works on Mac and Colab


def get_logger(name: str, log_file: str | None = None) -> logging.Logger:
    """Return a logger that writes to console and to logs/<log_file or name>.log.

    Args:
        name: logger name, normally ``__name__`` of the calling module.
        log_file: optional file stem; defaults to the last part of ``name``.
    Returns:
        Configured ``logging.Logger`` (handlers added only once per name).
    """
    logger = logging.getLogger(name)  # same object returned for same name
    if logger.handlers:  # already configured: avoid duplicate lines
        return logger
    logger.setLevel(logging.INFO)  # INFO by default; DEBUG is too noisy for batch runs
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    console = logging.StreamHandler()  # visible in Colab cell output
    console.setFormatter(fmt)
    logger.addHandler(console)
    LOG_DIR.mkdir(parents=True, exist_ok=True)  # create logs/ on first use
    stem = log_file or name.split(".")[-1]  # e.g. "petct.qc" -> "qc"
    fileh = logging.FileHandler(LOG_DIR / f"{stem}.log")  # persistent copy
    fileh.setFormatter(fmt)
    logger.addHandler(fileh)
    return logger


def git_commit() -> str:
    """Return the short git commit hash, or 'nogit' if not in a repository."""
    try:  # git may be absent on some runtimes
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, cwd=LOG_DIR.parent, check=True)
        return out.stdout.strip()  # e.g. "a1b2c3d"
    except Exception:  # noqa: BLE001 - provenance must never crash a run
        return "nogit"


class RunRecord:
    """Context manager that appends one provenance line to logs/runs.jsonl.

    Usage::

        with RunRecord("phase1_qc", seed=42, params=cfg) as rec:
            ...
            rec.metrics["n_pass"] = 1590
    """

    def __init__(self, step: str, seed: int | None = None, params: dict | None = None):
        self.step = step  # short name of the pipeline step
        self.seed = seed  # random seed used, if any
        self.params = params or {}  # config values that affect results
        self.metrics: dict = {}  # filled by caller with headline results
        self._t0 = 0.0  # start time, set on __enter__

    def __enter__(self) -> "RunRecord":
        self._t0 = time.time()  # start the clock
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        rec = {
            "step": self.step,
            "commit": git_commit(),
            "seed": self.seed,
            "host": platform.node(),
            "python": platform.python_version(),
            "started": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(self._t0)),
            "seconds": round(time.time() - self._t0, 1),
            "status": "error" if exc_type else "ok",
            "error": repr(exc) if exc else None,  # exact exception for ERRORS.md
            "params": self.params,
            "metrics": self.metrics,
        }
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(LOG_DIR / "runs.jsonl", "a") as f:  # append-only audit trail
            f.write(json.dumps(rec, default=str) + "\n")
        return False  # never swallow exceptions
