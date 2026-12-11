"""VLM-paper-style architecture figure (docs/figures/workflow.png): two streams, quantitative (3D seg -> table -> rules)
and visual (MIPs -> SigLIP ViT -> image tokens), merging in MedGemma (Gemma-3 decoder + LoRA) -> report -> TheraTrace-Check.
Thumbnails are real 2D projections of DEEP-PSMA train_0030 (argv[1], from ga_render_case.py)."""
import sys
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.colors import ListedColormap
plt.rcParams.update({"font.family": "DejaVu Sans"})
d = np.load(sys.argv[1]); asp = float(d["asp"])
INK, MUT, RULE = "#1f2328", "#57606a", "#d0d7de"
C_SEG, C_VIS, C_LLM, C_RULE, C_CHK = "#dbe9f6", "#e8f3e8", "#fdeede", "#f3e8fb", "#fde2e1"
E_SEG, E_VIS, E_LLM, E_RULE, E_CHK = "#2f6fae", "#3d8b40", "#d9822b", "#7b4bb0", "#c62828"
fig = plt.figure(figsize=(16, 7.2), dpi=200); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 160); ax.set_ylim(0, 72); ax.axis("off")

def thumb(img, x, y, w, h, vmax, cmap="gray_r", ov=None, ocol=None):
    a = fig.add_axes([x / 160, y / 72, w / 160, h / 72])
    a.imshow(np.clip(img, 0, vmax)[::-1], cmap=cmap, vmin=0, vmax=vmax, aspect="auto")
    if ov is not None:
        m = ov[::-1].astype(float); a.imshow(np.ma.masked_where(m == 0, m), cmap=ListedColormap([ocol]), alpha=.8, aspect="auto")
    a.set_xticks([]); a.set_yticks([]); [s.set_edgecolor(RULE) for s in a.spines.values()]

def block(x, y, w, h, fc, ec, title, sub=None, tag=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h / 2 + (1.6 if sub else 0), title, ha="center", va="center", fontsize=11.5, weight="bold", color=INK)
    if sub: ax.text(x + w / 2, y + h / 2 - 2.2, sub, ha="center", va="center", fontsize=8.8, color=MUT)
    if tag:
        t, col = tag; ax.text(x + w - 0.6, y + h - 0.4, t, ha="right", va="top", fontsize=8.5, color=col, weight="bold")

def arr(x0, y0, x1, y1, c=INK, rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=14, lw=1.4, color=c, connectionstyle=f"arc3,rad={rad}"))

def tokens(x, y, n, col, w=1.5, gap=0.35):
    for i in range(n): ax.add_patch(Rectangle((x + i * (w + gap), y), w, 2.4, fc=col, ec="white", lw=.6))
    return x + n * (w + gap)

FROZEN, LORA, CODE = ("❄ frozen", "#2f6fae"), ("LoRA ▲ trained", "#d9822b"), ("{ } code", "#7b4bb0")
# ---- inputs
ax.text(2, 69, "Input · paired PET/CT", fontsize=12, weight="bold", color=INK)
ct = np.where(d["ct"] == 0, -1000, d["ct"]).clip(-160, 240) + 160
for i, (img, vm, cm, lab) in enumerate([(ct, 400, "gray", "CT"), (d["psma"], 12, "gray_r", "PSMA"), (d["fdg"], 8, "gray_r", "FDG")]):
    thumb(img, 2 + i * 8.2, 41, 7.4, 24, vm, cm); ax.text(5.7 + i * 8.2, 39.4, lab, ha="center", fontsize=9, color=MUT)
# ---- stream 1: quantitative
ax.text(31, 69, "① Quantitative stream", fontsize=10.5, weight="bold", color=E_SEG)
arr(27.5, 53, 31.5, 53)
block(32, 46, 20, 14, C_SEG, E_SEG, "LesionTracer", "3D nnU-Net ResEnc-L\n5-fold · CT+PET", FROZEN)
arr(52.8, 53, 56.2, 53)
thumb(d["psma"], 56.5, 41, 7.4, 24, 12, ov=d["seg_psma"], ocol=E_SEG); ax.text(60.2, 39.4, "lesion mask", ha="center", fontsize=9, color=MUT)
arr(64.5, 53, 68, 53)
# lesion table graphic
ax.add_patch(FancyBboxPatch((68.5, 44), 19, 18, boxstyle="round,pad=0.3,rounding_size=1", fc="white", ec=E_SEG, lw=1.4))
ax.text(78, 59.6, "Lesion table", ha="center", fontsize=10.5, weight="bold", color=INK)
for j, (k_, v_) in enumerate([("PSMA SUVmax", "66.0"), ("PSMA TTB", "1531 mL"), ("FDG TTB", "1261 mL"),
                               ("FDG+/PSMA−", "37.1 mL"), ("liver SUVmean", "4.2")]):
    ax.text(70, 56.3 - j * 2.55, k_, fontsize=7.8, color=INK); ax.text(86.3, 56.3 - j * 2.55, v_, fontsize=7.8, color=INK, ha="right")
ax.text(78, 45.0, "train_0030 · model output", ha="center", fontsize=7.4, color=MUT, style="italic")
arr(88, 53, 91.5, 53)
block(92, 46, 17, 14, C_RULE, E_RULE, "Rules engine", "TheraP · VISION\nFDG screen", CODE)
# trace json
arr(100.5, 46, 100.5, 37.5, E_RULE)
ax.add_patch(FancyBboxPatch((90.5, 25.5), 20, 11.5, boxstyle="round,pad=0.3,rounding_size=1", fc="#faf7fd", ec=E_RULE, lw=1))
for j, t in enumerate(['{"TheraP": "ineligible",', ' "SUVmax≥20": 66 ✓,', ' "FDG+/PSMA−<1 mL": 37 ✗}']):
    ax.text(91.3, 34.4 - j * 3.2, t, fontsize=7.9, family="DejaVu Sans Mono", color=INK)
ax.text(111.3, 31.2, "decision\ntrace", ha="left", fontsize=8.5, color=E_RULE)
# ---- stream 2: visual
ax.text(31, 33, "② Visual stream", fontsize=10.5, weight="bold", color=E_VIS)
thumb(d["psma"], 32, 6, 6.4, 22, 12); thumb(d["fdg"], 39.2, 6, 6.4, 22, 8)
ax.text(39, 4, "PET MIPs · SUV 0–10 · 896 px", ha="center", fontsize=8.5, color=MUT)
arr(46.3, 15, 49.7, 15)
block(50, 8, 15, 14, C_VIS, E_VIS, "SigLIP ViT", "image encoder", FROZEN)
arr(65.8, 14.7, 68.5, 14.7)
end = tokens(69, 13.5, 8, "#7cb87f"); ax.text(76.5, 10.6, "image tokens (256 / MIP)", ha="center", fontsize=8.3, color=MUT)
# text tokens from table+trace
tx = tokens(69, 24, 8, "#c9a5e8"); ax.text(76.5, 21.0, "text tokens: table + trace", ha="center", fontsize=8.3, color=MUT)
arr(74, 43.6, 74, 27, E_SEG, 0)
arr(90.2, 28, tx + 0.3, 25.6, E_RULE, 0.0)
# ---- LLM
arr(end + 0.5, 14.7, 117.5, 14.7)
arr(tx + 0.5, 25.2, 117.5, 21.5)
block(118, 9, 19, 17, C_LLM, E_LLM, "MedGemma-4B", "Gemma-3 decoder\nwrites the report + the why", LORA)
arr(137.8, 17.5, 141, 17.5)
# report + checker
ax.add_patch(FancyBboxPatch((141.5, 5.5), 17, 24, boxstyle="round,pad=0.3,rounding_size=1", fc="white", ec=E_LLM, lw=1.2))
rep = ["IMPRESSION", "PSMA-avid disease,", "SUVmax 66 ✓. FDG-avid,", "PSMA-negative disease", "37 mL ✓ meets TheraP", "exclusion ✓: not", "eligible ✓."]
for j, t in enumerate(rep):
    ax.text(142.5, 27 - j * 3, t, fontsize=8.3, color=INK, weight="bold" if j == 0 else "normal")
ax.text(150, 3.2, "report", ha="center", fontsize=8.5, color=MUT)
arr(150, 30, 150, 41.5, E_CHK)
block(140.5, 42, 19, 14, C_CHK, E_CHK, "TheraTrace-Check", "numbers · decision\nreason · site", ("✓ / ✗ score", E_CHK))
arr(110, 53, 140, 52, E_CHK, -0.15); ax.text(125, 57.2, "reference values", ha="center", fontsize=8.3, color=E_CHK)
# legend
ax.text(2, 1.5, "❄ frozen pretrained   ▲ LoRA fine-tuned   { } deterministic code   ·   the LLM never decides eligibility; it explains the rules-engine decision, and TheraTrace-Check verifies every claim",
        fontsize=8.6, color=MUT)
fig.savefig("docs/figures/workflow.png", dpi=200, facecolor="white"); print("ok")
