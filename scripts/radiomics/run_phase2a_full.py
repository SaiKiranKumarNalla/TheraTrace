"""Phase 2a full run (executed ON the Colab VM, detached): stream all 1038 studies -> QC + features -> Drive.
Resumable: re-launching skips cases listed in derived/stream_progress.json."""
import pathlib, sys, yaml, logging
sys.path.insert(0, "/content/petct/src")
logging.getLogger("radiomics").setLevel(logging.ERROR)  # pyradiomics INFO lines would flood the log
from petct import stream, pipeline
from petct.runlog import RunRecord
cfg = yaml.safe_load(open("/content/petct/configs/data.yaml"))
out = pathlib.Path(cfg["drive"]["derived"]); out.mkdir(parents=True, exist_ok=True)
raw = pathlib.Path(cfg["drive"]["raw"]) if cfg["batch"]["keep_raw"] else None  # raw NIfTI kept for Tier 2
zf = stream.open_hf_autopet(cfg["source"]["hf_repo"])
with RunRecord("phase2a_full", params={"batch": cfg["batch"], "radiomics": cfg["radiomics"]}) as rec:
    rec.metrics["n_ok"] = stream.stream_batches(zf, pathlib.Path(cfg["vm"]["scratch"]), out / "stream_progress.json",
                                                cfg["batch"]["size"], lambda c, p: pipeline.process_case(c, p, cfg, out),
                                                raw_dest=raw, reopen=lambda: stream.open_hf_autopet(cfg["source"]["hf_repo"]))
import shutil; shutil.copy("/content/petct/logs/runs.jsonl", out / "runs.jsonl")
print("PHASE2A_DONE", rec.metrics)
