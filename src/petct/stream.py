r"""Batch streaming of autoPET III studies from the remote zip, without a full download.

Strategy
--------
The merged autoPET III package is one ~120 GB zip on fdat. A zip keeps a central
directory at its end, so with HTTP range requests (``remotezip``) we can list every
member and pull only the bytes of the files for one study. Each batch:

    remote zip --(range GET)--> VM scratch --> callback (QC / features) --> Drive
                                         \--> optional copy of raw NIfTI to Drive

Progress is stored in ``derived/stream_progress.json`` so a Colab disconnect only
loses the batch in flight. If the server refuses range requests, ``open_remote``
raises ``RangeNotSupported`` and the notebook falls back to a full download to Drive.
"""
from __future__ import annotations

import json  # progress file
import re  # parse case ids from member names
import shutil  # copy raw files to Drive, clear scratch
from collections import defaultdict  # group zip members by case
from pathlib import Path  # filesystem paths
from typing import Callable, Iterable, Iterator

import requests  # resolve record file list, probe range support

from petct.runlog import get_logger

log = get_logger(__name__, "stream")

# nnU-Net layout (fdat): imagesTr/<case>_0000.nii.gz (CT), _0001 (PET); labelsTr/<case>.nii.gz
# HF autoPET-III-Lite layout: Images-CT/<case>_0000, Images-PET/<case>_0001, Masks/<case>.nii.gz
_CASE_RE = re.compile(r"(?:imagesTr|labelsTr|Images-PET|Images-CT|Masks)/(?P<case>[^/]+?)(?:_000[01])?\.nii\.gz$")


class RangeNotSupported(RuntimeError):
    """Raised when the host does not honour HTTP Range requests."""


def resolve_zip_url(record_api: str, timeout: float = 60.0) -> str:
    """Return the download URL of the largest .zip in an InvenioRDM (fdat) record.

    Args:
        record_api: ``.../api/records/<id>/files`` endpoint.
        timeout: seconds before giving up on the HTTP call.
    Returns:
        Direct content URL of the biggest zip (the imaging package, not metadata).
    Raises:
        ValueError: no zip file in the record.
    """
    r = requests.get(record_api, timeout=timeout)  # JSON listing of record files
    r.raise_for_status()  # surface 4xx/5xx immediately
    entries = [e for e in r.json()["entries"] if e["key"].endswith(".zip")]
    if not entries:
        raise ValueError(f"No .zip in record {record_api}")
    best = max(entries, key=lambda e: e.get("size", 0))  # the imaging archive is the largest
    log.info("Resolved zip %s (%.1f GB)", best["key"], best.get("size", 0) / 1e9)
    return best["links"]["content"]


def probe_range(url: str, timeout: float = 60.0) -> bool:
    """Return True if ``url`` answers a 1-byte Range request with HTTP 206."""
    r = requests.get(url, headers={"Range": "bytes=0-0"}, timeout=timeout,
                     stream=True, allow_redirects=True)  # follow fdat redirect to storage
    ok = r.status_code == 206  # 206 Partial Content = range supported
    r.close()  # do not download the body
    log.info("Range probe %s -> HTTP %s", url, r.status_code)
    return ok


def open_remote(url: str, timeout: float = 60.0):
    """Open the remote zip via range requests.

    Returns:
        ``remotezip.RemoteZip`` object (behaves like ``zipfile.ZipFile``).
    Raises:
        RangeNotSupported: if the server ignores Range headers.
    """
    if not probe_range(url):
        raise RangeNotSupported(url)
    from remotezip import RemoteZip  # imported lazily: only needed on Colab

    # E12: without a timeout a stalled HTTPS read blocked the full run for >1 h (py-spy: SSLSocket.recv_into)
    return RemoteZip(url, timeout=timeout)  # kwargs are forwarded to requests


def group_cases(names: Iterable[str]) -> dict[str, list[str]]:
    """Group zip member names into studies.

    Args:
        names: member paths from the zip.
    Returns:
        ``{case_id: [member, ...]}`` sorted by case id; non-image members ignored.
    """
    groups: dict[str, list[str]] = defaultdict(list)
    for n in names:
        m = _CASE_RE.search(n)  # only NIfTI images / labels match
        if m:
            groups[m.group("case")].append(n)
    return dict(sorted(groups.items()))  # deterministic order for resumable batching


def batched(items: list[str], size: int) -> Iterator[list[str]]:
    """Yield consecutive chunks of ``items`` of length ``size`` (last may be shorter)."""
    for i in range(0, len(items), size):
        yield items[i:i + size]


def _load_progress(path: Path) -> set[str]:
    """Return the set of case ids already processed (empty if no progress file)."""
    return set(json.loads(path.read_text())) if path.exists() else set()


def _save_progress(path: Path, done: set[str]) -> None:
    """Atomically write processed case ids (write temp then rename)."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(sorted(done)))
    tmp.replace(path)  # rename is atomic: no half-written file after a crash


def stream_batches(zf, scratch: Path, progress_file: Path, batch_size: int,
                   process: Callable[[str, list[Path]], None],
                   raw_dest: Path | None = None, limit: int | None = None,
                   reopen: Callable[[], object] | None = None) -> int:
    """Extract studies batch by batch, run ``process`` on each, then free scratch.

    Args:
        zf: open zip-like object (``RemoteZip`` or ``zipfile.ZipFile``).
        scratch: VM directory for temporary extraction (wiped after each batch).
        progress_file: JSON list of finished case ids, enables resume.
        batch_size: studies per batch.
        process: callback ``(case_id, [local nifti paths]) -> None``; exceptions are
            logged and the case is *not* marked done, so it is retried next run.
        raw_dest: if given, raw files are copied here (Drive) before scratch is wiped.
        limit: optional cap on number of new cases (smoke tests).
        reopen: optional factory returning a fresh zip object, used after a failed download (E12).
    Returns:
        Number of cases processed successfully in this call.
    """
    cases = group_cases(zf.namelist())  # reads only the central directory
    done = _load_progress(progress_file)
    todo = [c for c in cases if c not in done][:limit]  # resume where we stopped
    log.info("%d cases in zip, %d done, %d to process", len(cases), len(done), len(todo))
    n_ok = 0
    for batch in batched(todo, batch_size):
        scratch.mkdir(parents=True, exist_ok=True)
        for case in batch:
            try:
                paths = None
                for attempt in range(3):  # E12: retry transient network stalls/timeouts
                    try:
                        paths = [Path(zf.extract(m, scratch)) for m in cases[case]]  # range GETs
                        break
                    except Exception as e:  # noqa: BLE001
                        log.warning("Case %s download attempt %d failed: %r", case, attempt + 1, e)
                        if reopen is not None:
                            zf = reopen()  # fresh HTTP connections after a stall
                if paths is None:
                    raise RuntimeError(f"download failed 3x for {case}")
                process(case, paths)  # QC / features; writes its own outputs
                if raw_dest is not None:
                    for p in paths:  # keep relative layout (imagesTr/labelsTr) on Drive
                        dst = raw_dest / p.relative_to(scratch)
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, dst)
                done.add(case)
                n_ok += 1
            except Exception as e:  # noqa: BLE001 - one bad study must not kill the run
                log.error("Case %s failed: %r", case, e)  # copy into ERRORS.md if systematic
        _save_progress(progress_file, done)  # checkpoint after every batch
        shutil.rmtree(scratch, ignore_errors=True)  # free VM disk before next batch
        log.info("Batch done: %d/%d total", len(done), len(cases))
    return n_ok


class MultiZip:
    """Present several remote zips (e.g. HF Images-CT / Images-PET / Masks) as one zip.

    Only ``namelist`` and ``extract`` are needed by ``stream_batches``; each member
    name is routed to the zip that contains it. Added 2026-11-30 when fdat timed out
    (ERRORS.md E1/E5) and the HF mirror ``YongchengYAO/autoPET-III-Lite`` was adopted.
    """

    def __init__(self, zips: list):
        self._owner = {n: z for z in zips for n in z.namelist()}  # member name -> its zip

    def namelist(self) -> list[str]:
        """All member names across the wrapped zips."""
        return list(self._owner)

    def extract(self, member: str, path: Path) -> str:
        """Extract ``member`` from whichever zip holds it (range GET for RemoteZip)."""
        return self._owner[member].extract(member, path)


def open_hf_autopet(repo: str = "YongchengYAO/autoPET-III-Lite", timeout: float = 60.0,
                    files: tuple[str, ...] = ("Images-CT.zip", "Images-PET.zip", "Masks.zip")) -> MultiZip:
    """Open the three autoPET-III-Lite zips on Hugging Face as one streamable MultiZip."""
    base = f"https://huggingface.co/datasets/{repo}/resolve/main/"  # public, ungated
    return MultiZip([open_remote(base + f, timeout) for f in files])  # each checked for Range support


# ---------------------------------------------------------------- where segmentation predictions are read from
def pred_root() -> str:
    """Folder (or rclone remote) holding the LesionTracer masks ``<patient>_<tracer>.nii.gz``.

    Set ``PETCT_PRED_DIR`` to a local folder (e.g. the --out-dir of scripts/pipeline/segment_lesiontracer.py) to run fully
    offline; otherwise ``paths.pred_dir_default`` of configs/pipeline.yaml is used (default: the Google Drive remote of
    the published run, read with rclone).

    Returns:
        Local folder path or rclone remote path, without a trailing slash.
    """
    import os  # environment variable
    default = "gdrive:autopet_project/preds/deep_psma"  # published run; also the fallback when petct.config is absent
    import importlib  # lazy import: build_kernel.py concatenates this file into a flat Kaggle kernel without petct
    try:
        default = importlib.import_module("petct.config").cfg_get("paths.pred_dir_default")  # configs/pipeline.yaml
    except ImportError:  # flat Kaggle kernel: no petct package, keep the built-in default
        pass
    return os.environ.get("PETCT_PRED_DIR", default).rstrip("/")


def pred_copy_cmd() -> list[str]:
    """Command prefix that copies one prediction file: ``cp`` for a local folder, ``rclone copyto`` for a remote.

    The prediction root is a remote when it starts with an rclone remote name (``name:``, two or more characters, so a
    Windows drive letter such as ``C:`` stays local).

    Returns:
        Argument list to which the source and destination paths are appended.
    """
    import os  # environment variable
    import re  # rclone remote prefix
    if "PETCT_PRED_DIR" in os.environ:
        return ["cp"]  # explicit local folder (unchanged behaviour)
    remote = re.match(r"^[\w.-]{2,}:", pred_root()) is not None  # "gdrive:..." -> rclone; "/data/preds" -> cp
    return ["rclone", "copyto"] if remote else ["cp"]
