"""Graphical abstract: the expert-free chain. One upload (CT + PSMA PET + FDG PET) -> segmentation -> measurements with
TotalSegmentator organ labels and unexplained uptake -> eligibility per criterion (rules 2.1, code) -> hard checks + MedGemma 2
(26B, zero-shot) report and accept/flag -> AUTO or REVIEW. The expert outlines appear only in the evaluation strip at the bottom.
All numbers are real outputs for DEEP-PSMA train_0030 (harmonised model; docs/eligibility_traces.jsonl and
drive_sync/eval/discordance.csv), except the report wording, which is labelled illustrative until the reporter is run.
Input: 2D projections from scripts/ga_render_case.py (argv[1]); output docs/figures/graphical_abstract.png."""
import json, sys
from collections import Counter
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
d = np.load(sys.argv[1]); asp = float(d["asp"])
PID = "train_0030"
tr = {json.loads(l)["source"]: json.loads(l) for l in open("docs/eligibility_traces.jsonl") if f'"{PID}"' in l}
row = pd.read_csv("drive_sync/eval/discordance.csv").set_index("patient").loc[PID]
pipe = next(json.loads(l) for l in open("drive_sync/cases/pipeline.jsonl") if f'"{PID}"' in l)  # expert-free pipeline record
qc, case = pipe["qc"], pipe["case"]
ev = pd.read_csv("docs/eval_qc.csv")  # evaluation against the expert (only used in the bottom strip)
silent = lambda v: int((~ev[f"{v}_review"].astype(bool) & (ev["wrong_decisions_rules20" if v == "V0" else "wrong_decisions"].fillna("") != "")).sum())
sites = Counter(l["region"] for l in case["psma_lesions"])  # PSMA lesions per organ-label region
INK, MUT, RED, BLU, ORG, GRN, RULE, PUR = "#1b1f23", "#5f6b73", "#c62828", "#1565c0", "#ef6c00", "#2e7d32", "#d0d7de", "#6a1b9a"

fl = lambda a: a[::-1]
def show(ax, img, vmax, cmap="gray_r"):
    ax.imshow(fl(np.clip(img, 0, vmax)), cmap=cmap, vmin=0, vmax=vmax, aspect=asp, interpolation="lanczos"); ax.axis("off")
def overlay(ax, m, col, a=0.75):
    mm = fl(m).astype(float); ax.imshow(np.ma.masked_where(mm == 0, mm), cmap=ListedColormap([col]), alpha=a, aspect=asp)
def box(ax, x, y, w, h, fc, ec=None, r=0.02, lw=0.8, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec or fc, lw=lw, ls=ls))
def farrow(a, b, c="#9aa5ad", lw=2.2, rad=0.0):
    fig.add_artist(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=16, color=c, lw=lw,
                                   connectionstyle=f"arc3,rad={rad}"))

fig = plt.figure(figsize=(16, 8.2), dpi=200)
fig.text(0.012, 0.962, "Does a zero-shot autoPET model change LuPSMA eligibility?", fontsize=17, weight="bold", color=INK)
fig.text(0.012, 0.930, "Expert-free chain: segment → measure with organ labels → eligibility per criterion → MedGemma decides AUTO or REVIEW · "
         "expert used only to evaluate · DEEP-PSMA (100 mCRPC patients, PSMA + FDG PET/CT)", fontsize=10.5, color=MUT)
heads = [(0.012, "1", "Upload scan", 0.25), (0.285, "2", "Segment", 0.125), (0.425, "3", "Measure + organs", 0.125),
         (0.565, "4", "Eligibility per criterion (code)", 0.205), (0.785, "5", "MedGemma 2 · review?", 0.203)]
for x, n, t, w in heads:
    fig.text(x, 0.878, n, fontsize=13, weight="bold", color="white", bbox=dict(boxstyle="circle,pad=0.25", fc=RED, ec=RED))
    fig.text(x + 0.022, 0.876, t, fontsize=11.5, weight="bold", color=INK)
    fig.add_artist(plt.Line2D([x, x + w], [0.862, 0.862], color=RULE, lw=1))

y0, h = 0.33, 0.43
# 1 upload
for i, (img, vmax, cm, lab) in enumerate([(np.where(d["ct"] == 0, -1000, d["ct"]).clip(-160, 240) + 160, 400, "gray", "CT"),
                                          (d["psma"], 12, "gray_r", "PSMA PET"), (d["fdg"], 8, "gray_r", "FDG PET")]):
    ax = fig.add_axes([0.012 + i * 0.085, y0, 0.08, h]); show(ax, img, vmax, cm); ax.set_title(lab, fontsize=9.5, color=MUT, pad=3)

# 2 segment: U-Net icon + PSMA overlay
ax = fig.add_axes([0.29, 0.785, 0.115, 0.065]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
hs = [0.9, 0.68, 0.48, 0.3]; xe = [0.0, 0.11, 0.22, 0.33]; xd = [0.92, 0.81, 0.70, 0.59]
for i, hh in enumerate(hs):
    yy = 1 - hh - i * 0.04
    box(ax, xe[i], yy, 0.07, hh, "#bbdefb", BLU, r=0.01); box(ax, xd[i], yy, 0.07, hh, "#bbdefb", BLU, r=0.01)
    if i < 3: ax.plot([xe[i] + 0.07, xd[i]], [yy + hh - 0.08] * 2, color="#90a4ae", lw=0.7, ls=(0, (3, 2)))
box(ax, 0.45, 0.0, 0.06, 0.3, BLU, r=0.01)
ax = fig.add_axes([0.285, y0, 0.125, h]); show(ax, d["psma"], 12); overlay(ax, d["seg_psma"], BLU, 0.6)
ax.set_title("LesionTracer U-Net ❄ frozen", fontsize=9, color=BLU, pad=3)

# 3 measure: FDG + discordance overlay, then the measurement table (TTB first: it is what clinicians quote)
ax = fig.add_axes([0.425, y0, 0.125, h]); show(ax, d["fdg"], 8); overlay(ax, d["seg_fdg"], ORG, 0.55); overlay(ax, d["disc"], RED, 0.95)
ax.set_title("FDG (orange) · FDG+/PSMA− (red)", fontsize=9, color=MUT, pad=3)
h_ = case["trace"]  # rules 2.1 trace from the pipeline
v = {c["criterion"]: c["value"] for r in h_ for c in r["criteria"]}
ax = fig.add_axes([0.285, 0.155, 0.265, 0.165]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
box(ax, 0, 0.0, 1, 1, "#f6f8fa", RULE, r=0.03)
meas = [("PSMA TTB", f"{row['harm_psma_ttb_ml']:.0f} mL"), ("FDG TTB", f"{row['harm_fdg_ttb_ml']:.0f} mL"),
        ("PSMA SUVmax", f"{v['PSMA SUVmax >= 20']:.0f}"), ("faintest target SUVmax", f"{v['target lesions (<= 5, long axis >= 10 mm) SUVmax >= 10']:.1f}"),
        ("FDG+/PSMA−", f"{v['FDG+/PSMA- disease < 1.0 mL']:.0f} mL"), ("liver SUVmean", f"{row['psma_liver_suvmean']:.1f}"),
        ("bone · visc. · soft", f"{sites['bone']} · {sites['visceral']} · {sites['soft_tissue']}"),
        ("unexplained (PSMA)", f"{qc['tracers']['PSMA']['unexplained_ml']:.0f} mL")]
for i, (k, val) in enumerate(meas):
    x = 0.04 + (i % 2) * 0.5; y = 0.85 - (i // 2) * 0.235
    ax.text(x, y, k, fontsize=8.6, color=MUT, va="center"); ax.text(x + 0.43, y, val, fontsize=9.2, color=INK, ha="right", va="center", weight="bold")
fig.text(0.287, 0.335, "organ labels: TotalSegmentator (site of every lesion, normal-uptake organs)", fontsize=7.4, color=MUT, style="italic")
fig.text(0.567, 0.19, "+ radiomics (optional): failure analysis,\n  autoPET vs DEEP-PSMA domain shift", fontsize=7.8, color=PUR, ha="left", va="center",
         bbox=dict(boxstyle="round,pad=0.35", fc="white", ec=PUR, ls="--", lw=0.9))

# 4 eligibility matrix (criteria x trial)
ax = fig.add_axes([0.565, 0.255, 0.205, 0.58]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
colx = {"TheraP": 0.60, "VISION": 0.77, "FDG_screen": 0.93}
for t, x in [("TheraP", 0.60), ("VISION", 0.77), ("FDG\nscreen", 0.93)]:
    ax.text(x, 0.965, t, fontsize=9, weight="bold", color=INK, ha="center", va="top")
crit = [("PSMA SUVmax ≥ 20", "PSMA SUVmax >= 20", "TheraP"),
        ("target lesions SUVmax ≥ 10", "target lesions (<= 5, long axis >= 10 mm) SUVmax >= 10", "TheraP"),
        ("≥ 1 measurable PSMA lesion", ">= 1 measurable PSMA lesion", "VISION"),
        ("no lesion ≤ liver uptake", "no measurable lesion with SUVmax <= liver SUVmean", "VISION"),
        ("FDG+/PSMA− disease < 1 mL", "FDG+/PSMA- disease < 1.0 mL", "TheraP|FDG_screen")]
ok = {(r["rule"], c["criterion"]): c["pass"] for r in h_ for c in r["criteria"]}
for i, (lab, key, rules) in enumerate(crit):
    y = 0.80 - i * 0.105
    if i % 2 == 0: box(ax, 0, y - 0.045, 1, 0.09, "#f6f8fa", r=0.01)
    ax.text(0.01, y, lab, fontsize=8.6, color=INK, va="center")
    for rule, x in colx.items():
        if rule in rules.split("|"):
            p = ok[(rule, key)]
            ax.text(x, y, "✓" if p else "✗", fontsize=13, color=GRN if p else RED, ha="center", va="center", weight="bold")
        else:
            ax.text(x, y, "·", fontsize=10, color=RULE, ha="center", va="center")
ax.plot([0, 1], [0.305, 0.305], color=INK, lw=0.8)
dec = {r["rule"]: r["decision"] for r in h_}
exp = {r["rule"]: r["decision"] for r in tr["expert"]["rules"]}
ax.text(0.01, 0.235, "eligible?", fontsize=9, weight="bold", color=INK, va="center")

for rule, x in colx.items():
    e = dec[rule] == "eligible"; same = dec[rule] == exp[rule]
    box(ax, x - 0.065, 0.19, 0.13, 0.09, "#e8f5e9" if e else "#ffebee", GRN if e else RED, r=0.015)
    ax.text(x, 0.235, "✓ yes" if e else "✗ no", fontsize=8.6, weight="bold", color=GRN if e else RED, ha="center", va="center")
ax.text(0.01, 0.10, "no lesions on a scan → indeterminate → REVIEW", fontsize=7.6, color=MUT)
ax.text(0.01, 0.02, "rules 2.1 · deterministic · VISION = PET-only approximation", fontsize=7.4, color=MUT, style="italic")

# 5 MedGemma 2 (26B, zero-shot): free-form report, then accept/flag per tracer -> AUTO or REVIEW
ax = fig.add_axes([0.79, 0.785, 0.195, 0.065]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
for k in range(4): box(ax, k * 0.05, 0.0, 0.04, 1.0, "#c8e6c9", GRN, r=0.005)  # vision encoder
for k in range(8): box(ax, 0.26 + k * 0.045, 0.0, 0.035, 1.0, ORG, r=0.005)  # language model
ax.text(0.66, 0.5, "→ report + QC", fontsize=8, color=MUT, va="center")
fig.text(0.8, 0.768, "images ❄", fontsize=7, color=GRN, ha="center")
fig.text(0.875, 0.768, "MedGemma 2 26B · zero-shot ❄", fontsize=7, color=ORG, ha="center")
ax = fig.add_axes([0.785, 0.39, 0.203, 0.355]); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
box(ax, 0, 0.0, 1, 1, "#f6f8fa", RULE, r=0.02)
lines = [("Widespread PSMA-avid bone disease,", "normal"), ("right hip dominant (SUVmax 66).", "normal"),
         ("Colon uptake P2: likely physiological.", "normal"), ("FDG-avid, PSMA-negative disease 37 mL", "normal"),
         ("→ TheraP and FDG screen not met;", "normal"), ("VISION met.", "normal"),
         ("PSMA QC: accept   FDG QC: accept", "bold")]
for i, (t, w) in enumerate(lines):
    ax.text(0.05, 0.88 - i * 0.125, t, fontsize=8.5, color=INK, weight=w)
ok_ = qc["status"] == "AUTO"
for x, lab, on in [(0.79, "AUTO\nrelease decision", ok_), (0.892, "REVIEW\nhuman reads", not ok_)]:
    fig.text(x + 0.047, 0.32, lab, fontsize=8.6, weight="bold" if on else "normal", ha="center", va="center",
             color=(GRN if lab.startswith("AUTO") else RED) if on else MUT,
             bbox=dict(boxstyle="round,pad=0.45", fc=("#e8f5e9" if lab.startswith("AUTO") else "#ffebee") if on else "white",
                       ec=(GRN if lab.startswith("AUTO") else RED) if on else RULE, lw=1.2))
fig.text(0.785, 0.245, "REVIEW if: indeterminate rule · no lesions · MedGemma flags", fontsize=7.6, color=INK)
fig.text(0.785, 0.222, "✓ TheraTrace-Check checks number · decision · reason · site", fontsize=7.6, color=GRN)
fig.text(0.785, 0.199, "illustrative wording (26B run pending)", fontsize=7.4, color=MUT, style="italic")

# connecting arrows: one pipeline
yc = y0 + h / 2
for a, b in [(0.268, 0.283), (0.412, 0.423), (0.552, 0.563)]:
    farrow((a, yc), (b, yc))
farrow((0.772, 0.55), (0.787, 0.55), c=PUR, lw=2.2)
fig.text(0.7795, 0.575, "trace", fontsize=7.5, color=PUR, ha="center", style="italic")

# results strip
fig.add_artist(plt.Line2D([0.012, 0.988], [0.135, 0.135], color=INK, lw=1.2))
fig.text(0.988, 0.14, "evaluation only: expert outlines compared after the chain has run", fontsize=7.8, color=MUT, ha="right", style="italic")
res = [("0.96 · 0.94", "Dice after label harmonisation\nPSMA · FDG (raw 0.61 · 0.75)"), ("0.99", "PSMA TTB agreement\n(Spearman)"),
       ("+0.3 mL", "FDG+/PSMA− volume bias\n(raw model +4.6 mL)"), ("κ 0.69 · 0.52 · 0.49", "eligibility agreement\nVISION · TheraP · FDG screen"),
       (f"{silent('V0')} → {silent('V3')}", f"wrong decisions released unchecked\n(no QC → + unexplained uptake; {int(ev['V3_review'].sum())} to review)")]
for i, (big, small) in enumerate(res):
    x = 0.012 + i * 0.198
    fig.text(x, 0.075, big, fontsize=17, weight="bold", color=RED); fig.text(x, 0.008, small, fontsize=8.8, color=MUT)
fig.savefig("docs/figures/graphical_abstract.png", dpi=200, facecolor="white"); print("ok")
