# Phase 2 timing run: 5 real studies (FDG + PSMA) through process_case, outputs to a Drive test folder.
import subprocess, sys, pathlib, yaml, time, importlib
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "nibabel", "remotezip", "SimpleITK", "git+https://github.com/AIM-Harvard/pyradiomics.git"], check=True)  # fresh VM each session (E9, E8)
subprocess.run("cd /content && rm -rf petct && mkdir petct && tar xzf petct_code.tgz -C petct", shell=True, check=True)
r = subprocess.run("cd /content/petct && PYTHONPATH=src:tests python -m pytest -q tests | tail -1", shell=True, capture_output=True, text=True)
print("PYTEST:", r.stdout.strip())
sys.path.insert(0, "/content/petct/src")
import petct.runlog, petct.qc, petct.stream, petct.features, petct.pipeline
for m in (petct.runlog, petct.qc, petct.stream, petct.features, petct.pipeline): importlib.reload(m)  # E6
from petct import stream, pipeline
cfg = yaml.safe_load(open("/content/petct/configs/data.yaml"))
out = pathlib.Path("/content/drive/MyDrive/autopet_project/derived_timing2"); out.mkdir(parents=True, exist_ok=True)
zf = stream.open_hf_autopet(cfg["source"]["hf_repo"])
cases = stream.group_cases(zf.namelist())
pick = [c for c in cases if c.startswith("fdg")][:3] + [c for c in cases if c.startswith("psma")][:2]
sub = stream.MultiZip([]); sub._owner = {m: zf._owner[m] for c in pick for m in cases[c]}  # restrict to the 5 picks
t0 = time.time()
with petct.runlog.RunRecord("phase2_timing", params={"n": 5}) as rec:
    rec.metrics["n_ok"] = stream.stream_batches(sub, pathlib.Path("/content/scratch"), out / "progress.json", 5,
                                                lambda c, p: pipeline.process_case(c, p, cfg, out))
print("SEC_PER_CASE:", round((time.time() - t0) / 5, 1))
import pandas as pd
print(pd.read_csv(out / "patients.csv").round(1).to_string())
print("RADIOMICS rows/cols:", pd.read_csv(out / "radiomics.csv").shape)
