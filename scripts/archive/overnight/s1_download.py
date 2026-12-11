"""Step 1 (v3): fast download of LesionTracer weights + DEEP-PSMA zips (Zenodo) to the
petct-infer VM local disk, then md5-verify, unzip to /content/data, and archive zips on Drive.

WHY v3: benchmark on petct-infer (see logs/vm/session_log4.md and logs/vibe_s1_report.md)
showed single-connection = 0.93 MB/s, 16 python Range threads = 40 MB/s, aria2c 1 file x
16 conn = 88 MB/s, aria2c 3 files x 8 conn = 322 MB/s aggregate. So the engine is aria2c
(multi-connection, multi-file); a pure-python threaded Range downloader is kept as fallback
if aria2c cannot be installed. `apt-get update && apt-get install -y aria2` works on this VM
(aria2 1.37.0); the earlier silent failure was stale apt lists.
WHY local disk first: Drive FUSE is slow for unzip/random reads; inference reads /content/data.
WHY archive on Drive: a VM loss must not cost another ~28 GB download. Verified zips are skipped.
WHY LesionTracer first: weights are needed first; DEEP-PSMA case zips follow, 3 files at a time.
WHY .part/lock files: aria2c -c resumes its own partials via .aria2 control files; an flock
guards against two agents launching this script at once.
Units: bytes and MB/s (1e6) here; PET voxels are SUVbw, volumes mL, spacing mm elsewhere.

Run detached (authorized Step-1 workflow):
    nohup python /content/s1_download.py > /content/s1.log 2>&1 &
Progress: /content/s1.log and JSONL at
/content/drive/MyDrive/autopet_project/logs/s1_download.jsonl
"""
import fcntl
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import threading
import time
import zipfile

import requests

FILES = {  # name -> (zenodo record id, md5) from the Zenodo API, checked 2026-11-30
    "autoPET-3-LesionTracer.zip": ("14007247", "566016409b0bd14770c0b57c1f2873f1"),
    "0001-0020.zip": ("15281784", "ae8198db5e8fc975b192fcb955ac6aa8"),
    "0021-0040.zip": ("15281784", "66e985d54ca3b6d32c139c2e3ccb530a"),
    "0041-0060.zip": ("15281784", "2668fe23ac06e12455c49009502a9496"),
    "0061-0080.zip": ("15281784", "e95924233c1811d728983514aa4627f8"),
    "0081-0100.zip": ("15281784", "f77e122734e77b90ab41d0570a1e9b3f"),
}
ORDER = list(FILES)  # LesionTracer first, then DEEP-PSMA case zips in order
X_LT = 16  # connections for the LesionTracer zip alone (measured 88 MB/s)
X_PER_PSMA = 8  # connections per DEEP-PSMA zip (3 files x 8 measured 322 MB/s aggregate)
PSMA_AT_ONCE = 3  # concurrent DEEP-PSMA files (measured config)
FALLBACK_CONNS = 16  # python-thread fallback connections per file (measured 40 MB/s)
CHUNK = 1 << 20  # 1 MiB stream chunks
DL = pathlib.Path("/content/dl")
DATA = pathlib.Path("/content/data")
ARCH = pathlib.Path("/content/drive/MyDrive/autopet_project/external_zips")
LOG = pathlib.Path("/content/drive/MyDrive/autopet_project/logs")
LOCK = pathlib.Path("/content/s1_download.lock")
for d in (DL, DATA, ARCH, LOG):
    d.mkdir(parents=True, exist_ok=True)  # all targets exist before any download starts


def log(**k):
    """Append one JSON line to the Drive jsonl log and echo to stdout (nohup -> s1.log).

    Args:
        **k: event fields; a timestamp "t" is added automatically.
    """
    k["t"] = time.strftime("%FT%T")
    print(k, flush=True)
    with open(LOG / "s1_download.jsonl", "a") as f:
        f.write(json.dumps(k) + "\n")


def md5_of(p):
    """Stream md5 of a file in 16 MiB blocks. Returns hex digest (checked against Zenodo md5)."""
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def url_for(name):
    """Zenodo API content URL for a file name (record id from FILES)."""
    rec, _ = FILES[name]
    return f"https://zenodo.org/api/records/{rec}/files/{name}/content"


def remote_size(url):
    """Total object size in bytes from a 1-byte Range probe (Content-Range: bytes 0-0/SIZE).

    Raises RuntimeError if the server does not return a total.
    """
    r = requests.get(url, stream=True, timeout=30, headers={"Range": "bytes=0-0"})
    cr = r.headers.get("content-range", "")
    r.close()
    if "/" not in cr:
        raise RuntimeError(f"no content-range total for {url}: {cr!r}")
    return int(cr.split("/")[-1])


def ensure_aria2():
    """Return True if the aria2c binary is usable, installing it via apt if needed.

    apt-get update runs first because a stale package list is what made the earlier
    `apt-get install aria2` fail silently ("Unable to locate package"). The ldconfig
    warnings about oneAPI libs are harmless. Returns False if still unavailable.
    """
    if shutil.which("aria2c"):
        return True
    subprocess.run("apt-get update -qq 2>&1 | tail -2", shell=True)
    r = subprocess.run("apt-get install -y aria2 2>&1 | tail -3", shell=True,
                       capture_output=True, text=True)
    log(event="apt_install_aria2", rc=r.returncode, out=r.stdout.strip()[-300:])
    return shutil.which("aria2c") is not None


def download_aria2(name, x, max_retries=4):
    """Download one file with aria2c using `x` connections, resuming via -c (.aria2 control file).

    A pre-existing partial NOT started by aria2c (e.g. from wget) cannot be resumed by
    aria2c, so it is md5-checked by the caller first; here we just (re)start cleanly.
    Raises RuntimeError if all retries fail.
    """
    url, dst = url_for(name), DL / name
    for attempt in range(max_retries):
        # -c resumes aria2c's own partials; --file-allocation=none keeps size = real bytes
        cmd = ["aria2c", "-c", "-s", str(x), "-x", str(x), "--min-split-size=1M",
               "--file-allocation=none", "--summary-interval=0", "--console-log-level=warn",
               "-d", str(DL), "-o", name, url]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=6 * 3600)
        if r.returncode == 0 and dst.exists():
            return
        log(event="aria2_retry", file=name, attempt=attempt, rc=r.returncode,
            err=(r.stdout + r.stderr)[-300:])
        time.sleep(10)
    raise RuntimeError(f"aria2c failed for {name} after {max_retries} attempts")


def download_threads(name, nconn=FALLBACK_CONNS, max_retries=8):
    """Fallback: download one file with `nconn` parallel open-ended Range requests (requests lib).

    Each slice goes to its own .partNNN file so a kill resumes without holes; parts are
    joined into the target afterwards and md5-checked by the caller.
    """
    url, dst = url_for(name), DL / name
    total = remote_size(url)
    slice_len = (total + nconn - 1) // nconn
    parts = []
    for i in range(nconn):
        a = i * slice_len
        b = min(total - 1, a + slice_len - 1)
        if a > b:
            break
        parts.append((a, b, dst.with_suffix(dst.suffix + f".part{i:03d}")))
    errors = []

    def work(a, b, pp):
        try:
            slice_len_i = b - a + 1
            got = min(os.path.getsize(pp), slice_len_i) if os.path.exists(pp) else 0
            with open(pp, "ab") as f:
                while got < slice_len_i:
                    r = requests.get(url, stream=True, timeout=(15, 120),
                                     headers={"Range": f"bytes={a + got}-{b}"})
                    if r.status_code not in (200, 206):
                        r.close()
                        time.sleep(5)
                        continue
                    for chunk in r.iter_content(CHUNK):
                        f.write(chunk)
                        got += len(chunk)
                        if got >= slice_len_i:
                            break
                    r.close()
        except Exception as e:  # noqa: BLE001 - collect, raise on main thread
            errors.append(f"{pp.name}: {e}")

    for attempt in range(max_retries):
        threads = [threading.Thread(target=work, args=p) for p in parts]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if not errors:
            break
        log(event="threads_retry", file=name, attempt=attempt, errors=errors[:3])
        errors = []
    if errors:
        raise RuntimeError(f"threaded download failed for {name}: {errors[:3]}")
    with open(dst, "wb") as out:  # join parts in order on fast local disk
        for a, b, pp in parts:
            with open(pp, "rb") as pf:
                shutil.copyfileobj(pf, out, 1 << 24)
            os.remove(pp)


def fetch(name, use_aria2):
    """Download one file to DL/name with the fastest available engine. Returns total bytes."""
    total = remote_size(url_for(name))
    log(event="size", file=name, bytes=total)
    dst = DL / name
    if dst.exists() and os.path.getsize(dst) == total and md5_of(dst) == FILES[name][1]:
        log(event="already_ok", file=name)  # verified earlier: skip download entirely
        return total
    if dst.exists() and not (DL / (name + ".aria2")).exists():
        # foreign partial (e.g. wget): only keep it if it is complete AND md5-valid
        if not (os.path.getsize(dst) == total and md5_of(dst) == FILES[name][1]):
            os.remove(dst)  # aria2c cannot resume a non-aria2 partial; re-download is fast now
            log(event="stale_partial_removed", file=name)
    t0 = time.time()
    if use_aria2:
        download_aria2(name, X_LT if "LesionTracer" in name else X_PER_PSMA)
    else:
        download_threads(name)
    dt = time.time() - t0
    log(event="downloaded", file=name, seconds=round(dt, 1), bytes=total,
        MBps=round(total / 1e6 / max(dt, 1e-9), 2))
    return total


def process(name, use_aria2):
    """Pipeline for one file: Drive-archive resume or download, md5 verify, unzip, archive."""
    dst, arch = DL / name, ARCH / name
    if not dst.exists() and arch.exists() and md5_of(arch) == FILES[name][1]:
        shutil.copy(arch, dst)  # resume from Drive archive instead of re-hitting Zenodo
        log(event="resumed_from_drive", file=name)
    fetch(name, use_aria2)
    got = md5_of(dst)
    if got != FILES[name][1]:  # one clean retry: delete and re-download
        log(event="md5_mismatch_retry", file=name, got=got)
        os.remove(dst)
        fetch(name, use_aria2)
        got = md5_of(dst)
    if got != FILES[name][1]:
        raise SystemExit(f"md5 mismatch {name}: got {got} want {FILES[name][1]}")
    log(event="md5_ok", file=name)
    sub = DATA / ("lesiontracer" if "LesionTracer" in name else "deep_psma")
    sub.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with zipfile.ZipFile(dst) as z:
        z.extractall(sub)  # md5 verified above, so archive members are trusted
    log(event="unzipped", file=name, to=str(sub), seconds=round(time.time() - t0, 1))
    if not arch.exists():
        shutil.copy(dst, arch)  # archive the verified zip so a VM loss costs nothing
        log(event="archived", file=name, to=str(arch))


def main():
    """Entry point: LT first (joined), then DEEP-PSMA zips PSMA_AT_ONCE at a time; flock-guarded."""
    lockf = open(LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)  # never run two copies at once
    except BlockingIOError:
        log(event="S1_ALREADY_RUNNING")
        return
    use_aria2 = ensure_aria2()
    log(event="S1_START", engine="aria2c" if use_aria2 else "python_threads",
        x_lt=X_LT, x_per_psma=X_PER_PSMA, psma_at_once=PSMA_AT_ONCE, order=ORDER)
    process(ORDER[0], use_aria2)  # LesionTracer first, fully done before PSMA starts
    sem = threading.Semaphore(PSMA_AT_ONCE)
    threads = []

    def run(name):
        with sem:
            process(name, use_aria2)

    for name in ORDER[1:]:
        t = threading.Thread(target=run, args=(name,))
        t.start()
        threads.append(t)
    for t in threads:
        t.join()
    log(event="S1_DONE")


if __name__ == "__main__":
    main()
