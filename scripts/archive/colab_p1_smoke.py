# Phase 1 smoke test via `colab-main exec -s autopet-p1 -f scripts/colab_p1_smoke.py`:
# unpack code, run unit tests on Colab, stream 3 real studies from HF, QC them, print the rows.
import subprocess, sys, pathlib, yaml, time
subprocess.run("cd /content && rm -rf petct && mkdir petct && tar xzf petct_code.tgz -C petct", shell=True, check=True)
r = subprocess.run("cd /content/petct && PYTHONPATH=src python -m pytest -q tests | tail -1", shell=True, capture_output=True, text=True)
print("PYTEST:", r.stdout.strip())                                        # same suite on the Colab image
sys.path.insert(0, "/content/petct/src")
import importlib, petct.stream, petct.qc, petct.runlog  # kernel persists between exec calls (E6)
for m in (petct.runlog, petct.qc, petct.stream): importlib.reload(m)
from petct import stream
from petct.qc import qc_case, append_qc_row
from petct.runlog import RunRecord
cfg = yaml.safe_load(open("/content/petct/configs/data.yaml"))
D = pathlib.Path("/content/derived"); D.mkdir(exist_ok=True)              # VM disk until Drive mount is solved
t0 = time.time()
with RunRecord("phase1_smoke_hf", params={"limit": 3, "source": cfg["source"]["hf_repo"]}) as rec:
    zf = stream.open_hf_autopet(cfg["source"]["hf_repo"])
    print("N_CASES:", len(stream.group_cases(zf.namelist())))
    rec.metrics["n_ok"] = stream.stream_batches(zf, pathlib.Path("/content/scratch"), D / "stream_progress.json", 3,
                                                lambda c, p: append_qc_row(qc_case(c, p, cfg), D / "qc.csv"), limit=3)
print("SECONDS:", round(time.time() - t0))
import pandas as pd
print(pd.read_csv(D / "qc.csv").T.to_string())
subprocess.run("cp /content/petct/logs/runs.jsonl /content/derived/", shell=True)
