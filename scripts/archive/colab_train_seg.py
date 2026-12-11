"""Tier 2: fine-tune MONAI wholeBody CT SegResNet (low-res, Apache-2.0) for PET/CT lesions on a Colab L4.

Run detached (nohup) on the VM after `colab-main drivemount`. Resumable from Drive checkpoints.
Stage A: only new input/head layers train (protect pretrained features from random-head gradients).
Stage B: everything trains with a lower LR, cosine decay. Validation Dice on a fixed val subset.
Usage: python colab_train_seg.py [--hours 9] [--scratch]   (--scratch = no pretrained weights, control run)
"""
import argparse, json, os, pathlib, shutil, subprocess, sys, time
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "monai", "nibabel"], check=True)  # fresh VM (E9)
import numpy as np, pandas as pd, torch
from monai.data import DataLoader, Dataset
from monai.inferers import sliding_window_inference

sys.path.insert(0, "/content/petct/src")
from petct import seg  # Vibe-written, Claude-reviewed

ap = argparse.ArgumentParser()
ap.add_argument("--hours", type=float, default=9.0)        # wall-clock budget (compute units are the limit)
ap.add_argument("--scratch", action="store_true")           # control: random init
ap.add_argument("--iters_a", type=int, default=1000)       # stage A iterations
ap.add_argument("--lr_a", type=float, default=1e-3)
ap.add_argument("--lr_b", type=float, default=2e-4)
ap.add_argument("--batch", type=int, default=2)            # volumes per step (x num_samples patches each)
ap.add_argument("--val_every", type=int, default=1000)
ap.add_argument("--n_val", type=int, default=20)
args = ap.parse_args()

ROOT = pathlib.Path("/content/drive/MyDrive/autopet_project")
RUN = ROOT / "runs" / ("segresnet_scratch" if args.scratch else "segresnet_ctpre")
RUN.mkdir(parents=True, exist_ok=True)
LOCAL = pathlib.Path("/content/prep_local"); LOCAL.mkdir(exist_ok=True)
log = open(RUN / "train_log.jsonl", "a")
def L(**k):  # one JSON line per event: the training audit trail
    k["t"] = time.strftime("%FT%T"); log.write(json.dumps(k) + "\n"); log.flush(); print(k, flush=True)

torch.manual_seed(42); np.random.seed(42)  # determinism (AGENTS.md rule 7)
split = pd.read_csv(ROOT / "derived" / "split_tier2.csv")
tr = split[split.split == "train"].case_id.tolist()
va = split[split.split == "val"].sort_values("case_id").case_id.tolist()
va = va[:: max(1, len(va) // args.n_val)][: args.n_val]  # fixed, tracer-mixed val subset

# 1) Copy compressed npz from Drive to local disk once and store as .npy (fast mmap reads; Drive FUSE is slow)
t0 = time.time()
for c in tr + va:
    d = LOCAL / c
    if (d / "label.npy").exists():
        continue
    z = np.load(ROOT / "prep" / f"{c}.npz")
    d.mkdir(exist_ok=True); np.save(d / "image.npy", z["image"]); np.save(d / "label.npy", z["label"])
L(event="local_copy", n=len(tr) + len(va), seconds=round(time.time() - t0))

def load(c):
    """Read one study as MONAI dict: image fp32 [2,X,Y,Z], label uint8 [1,X,Y,Z]."""
    return {"image": np.load(LOCAL / c / "image.npy").astype(np.float32),
            "label": np.load(LOCAL / c / "label.npy")[None]}

class Vol(Dataset):
    """Loads a volume lazily per access (memory stays bounded) and applies transforms."""
    def __getitem__(self, i):
        return self.transform(load(self.data[i]))

dl = DataLoader(Vol(tr, seg.train_transforms()), batch_size=args.batch, shuffle=True, num_workers=6,
                persistent_workers=True, drop_last=True)

dev = torch.device("cuda")
pre = None if args.scratch else ROOT / "pretrained" / "model_lowres.pt"
if pre is not None and not pre.exists():  # fetch MONAI bundle weights once (Apache-2.0) and keep on Drive
    pre.parent.mkdir(exist_ok=True)
    subprocess.run(["wget", "-q", "-O", str(pre),
                    "https://huggingface.co/MONAI/wholeBody_ct_segmentation/resolve/main/models/model_lowres.pt"], check=True)
pre = None if pre is None else str(pre)
model = seg.build_model(pre).to(dev)
loss_fn = seg.loss_fn()
ckpt = RUN / "last.pt"
state = {"iter": 0, "best": -1.0, "stage": "A"}
opt = None

def make_opt(stage):
    """Fresh optimiser per stage: stage A trains only new layers at a higher LR."""
    seg.set_stage(model, stage)
    return torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                             lr=args.lr_a if stage == "A" else args.lr_b, weight_decay=1e-5)

if ckpt.exists():  # resume after a disconnect / new session
    c = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(c["model"]); state = c["state"]
    opt = make_opt(state["stage"]); opt.load_state_dict(c["opt"])
    L(event="resume", **state)
else:
    opt = make_opt("A")

scaler = torch.amp.GradScaler("cuda")  # fp16 AMP on L4 (bf16 also fine; fp16 is the safe default)
deadline = time.time() + args.hours * 3600
# Iterations available in the budget are estimated after the first 50 steps and used for cosine decay.
it_per_s, total_iters = None, None

def validate():
    """Mean Dice on the fixed val subset (sliding window on the full cropped volume)."""
    model.eval(); ds = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for c in va:
            d = load(c)
            x = torch.from_numpy(d["image"])[None].to(dev)
            y = sliding_window_inference(x, (96, 96, 96), 4, model, overlap=0.25)
            ds.append(seg.dice_score(y.argmax(1)[0].cpu().numpy(), d["label"][0]))
    model.train()
    return float(np.mean(ds))

model.train(); t_start = time.time(); it0 = state["iter"]
while time.time() < deadline:
    for b in dl:
        if time.time() >= deadline:
            break
        if state["stage"] == "A" and state["iter"] >= args.iters_a:
            state["stage"] = "B"; opt = make_opt("B"); L(event="stage_B", iter=state["iter"])
        if state["stage"] == "B" and total_iters:  # cosine decay over the estimated budget
            frac = min(1.0, (state["iter"] - args.iters_a) / max(1, total_iters - args.iters_a))
            for g in opt.param_groups:
                g["lr"] = args.lr_b * 0.5 * (1 + np.cos(np.pi * frac))
        x, y = b["image"].to(dev), b["label"].to(dev)
        with torch.autocast("cuda", dtype=torch.float16):
            loss = loss_fn(model(x), y)
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        state["iter"] += 1
        if state["iter"] - it0 == 50 and it_per_s is None:  # throughput estimate -> planned total iters
            it_per_s = 50 / (time.time() - t_start)
            total_iters = state["iter"] + int(it_per_s * (deadline - time.time()) * 0.9)  # 10% for validation
            L(event="throughput", it_per_s=round(it_per_s, 3), planned_total_iters=total_iters)
        if state["iter"] % 50 == 0:
            L(event="train", iter=state["iter"], stage=state["stage"], loss=round(float(loss), 4),
              lr=opt.param_groups[0]["lr"], gpu_gb=round(torch.cuda.max_memory_allocated() / 1e9, 1))
        if state["iter"] % args.val_every == 0:
            dice = validate(); L(event="val", iter=state["iter"], dice=round(dice, 4))
            if dice > state["best"]:
                state["best"] = dice; torch.save(model.state_dict(), RUN / "best.pt")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, RUN / ".last.tmp")
            os.replace(RUN / ".last.tmp", ckpt)  # atomic checkpoint for resume
dice = validate(); L(event="final_val", iter=state["iter"], dice=round(dice, 4), best=state["best"])
torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state}, ckpt)
L(event="done", **state)
