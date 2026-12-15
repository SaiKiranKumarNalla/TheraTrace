"""Publication figures for the preprint, styled for the Journal of Nuclear Medicine / EJNMMI.

Style: Arial 6.5-8 pt, bold lower-case panel letters, sentence-case axis labels with units, thin (0.5-0.75 pt) lines,
top/right spines removed, a neutral palette (black and greys plus one muted desaturated blue accent), Wilson 95%
CIs as thin error bars, dashed grey reference lines, rectangular schematics with plain arrows, and black-background
PET images arranged in tight, scale-consistent tiles with small in-image labels. Double-column width 7.09 in (180 mm).

Study framing: the AI segmenter (LesionTracer, zero-shot, harmonised) outlines disease, deterministic code applies
three eligibility rules (TheraP, VISION, FDG screen) to its outlines; MedGemma 26B (vision-language model, VLM)
reviews the AI contours (accept / flag) and writes reports in three arms (M1 images; M2 + measurements; M3 + QC
findings). Expert outlines give the reference decisions (evaluation only).

Outputs (names fixed: the Word build references them): graphical_abstract, fig1_pipeline, fig2_design,
fig3_test1_segmentation, fig4_cases, fig5_test1_decisions, fig6_test2_review, fig7_medgemma_cases, fig8_test2_reports.
Tables for the manuscript are written to docs/paper_tables.json by tables() (unchanged).
Inputs (all derived, no imaging volumes): drive_sync/eval/*.csv, drive_sync/cases/*.jsonl, drive_sync/mips/*.png
(2D MIP / fused-slice renders, allowed by AGENTS.md rule 6), docs/*.csv.  Output: docs/figures/paper/*.png
(+ copies in preprint/).  Usage: MPLBACKEND=Agg .venv/bin/python scripts/figures/paper_figures.py
"""
import json, math, re, shutil, textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # headless rendering (no display on the build machine)
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter, NullLocator
from PIL import Image

# ---------- style: JNM-like, one font, thin lines ----------
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "axes.titlesize": 7, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
                     "axes.linewidth": 0.6, "lines.linewidth": 0.75, "patch.linewidth": 0.5,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
                     "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2.5,  # compact tick/label spacing
                     "axes.spines.top": False, "axes.spines.right": False,  # open axes (no box)
                     "legend.frameon": False, "legend.handlelength": 1.2, "legend.handletextpad": 0.4,
                     "savefig.dpi": 400, "pdf.fonttype": 42, "axes.titlepad": 3})
W = 7.09  # double-column width, inches (180 mm)
INK, DARK, GREY, LIGHT, FAINT = "#1a1a1a", "#4d4d4d", "#8c8c8c", "#cccccc", "#eeeeee"  # neutral ramp
ACC = "#4f6d8a"  # the single muted accent (desaturated blue); everything else is grey/black
MID = "#666666"  # mid-dark grey used as the second category colour
C = {"psma": "#333333", "fdg": ACC, "excl": ACC, "incl": "#333333", "raw": "#b0b0b0"}  # semantic colours used throughout
CREDIT = "Data: DEEP-PSMA (CC BY-NC 4.0)"  # image credit printed under every figure that shows patient images
OUT = "docs/figures/paper"
LETTER_PT = 8.5  # panel-letter size (pt)


# ==================================================== generic helpers ====================================================
def save(fig, name):
    """Write the figure as a 400-dpi PNG to docs/figures/paper/ and copy it into preprint/ for the Word build.

    Args:
        fig: matplotlib Figure.
        name: output stem (no extension); must be one of the names the Word build references.
    Returns:
        None. The figure is closed after writing.
    """
    fig.savefig(f"{OUT}/{name}.png", bbox_inches="tight", pad_inches=0.03, facecolor="white")  # tight crop, white page
    shutil.copy(f"{OUT}/{name}.png", f"preprint/{name}.png")  # the Word build reads preprint/*.png
    plt.close(fig)  # free memory between figures


def wilson(k, n, z=1.96):
    """Wilson 95% CI for a proportion.

    Args:
        k: number of successes.
        n: number of trials (> 0).
        z: normal quantile (1.96 for 95%).
    Returns:
        (lo, hi) as proportions in [0, 1].
    """
    p = k / n; c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def axes_in(fig, x, y, w, h, **kw):
    """Add axes positioned in inches from the bottom-left corner of the figure.

    Args:
        fig: matplotlib Figure.
        x, y: lower-left corner (in).
        w, h: width and height (in).
        **kw: passed to fig.add_axes.
    Returns:
        The new Axes.
    """
    fw, fh = fig.get_size_inches()  # convert inches to figure fractions
    return fig.add_axes([x / fw, y / fh, w / fw, h / fh], **kw)


def canvas(fig):
    """Full-figure, invisible axes whose data units are inches; used to draw schematics, frames and free text.

    Args:
        fig: matplotlib Figure.
    Returns:
        Axes with x in [0, figure width] and y in [0, figure height] (inches), axis hidden.
    """
    fw, fh = fig.get_size_inches()
    cv = fig.add_axes([0, 0, 1, 1], zorder=-5)  # behind data axes so images draw on top
    cv.set_xlim(0, fw); cv.set_ylim(0, fh); cv.axis("off")
    return cv


def box(cv, x, y, w, h, ec=DARK, lw=0.6, ls="-", fc="none", z=0):
    """Plain rectangular frame (no rounding, no shadow) on an inch canvas.

    Args:
        cv: canvas Axes (inch units).
        x, y, w, h: lower-left corner, width, height (in).
        ec, lw, ls, fc: edge colour, line width (pt), line style, face colour.
        z: z-order.
    Returns:
        The Rectangle patch.
    """
    return cv.add_patch(Rectangle((x, y), w, h, ec=ec, fc=fc, lw=lw, ls=ls, zorder=z, clip_on=False))  # never clipped at the edge


def arrow(cv, p0, p1, c=DARK, lw=0.6):
    """Plain straight arrow from p0 to p1 (inch canvas), small filled head.

    Args:
        cv: canvas Axes.
        p0, p1: (x, y) tail and head (in).
        c: colour.
        lw: line width (pt).
    Returns:
        None.
    """
    cv.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="-|>", lw=lw, color=c, mutation_scale=5.5,
                                                      shrinkA=0, shrinkB=0))  # exact endpoints, no shrink


def letter_at(fig, x, y, s):
    """Bold lower-case panel letter at a figure position given in inches (top-left anchored).

    Args:
        fig: Figure.
        x, y: position of the letter's top-left corner (in).
        s: the letter.
    Returns:
        None.
    """
    fw, fh = fig.get_size_inches()
    fig.text(x / fw, y / fh, s, fontsize=LETTER_PT, fontweight="bold", ha="left", va="top")


def credit(fig):
    """Small grey dataset credit line under the figure (bottom right), for figures that show patient images.

    The text sits just below the figure area; save() uses bbox_inches="tight", which grows the page to include it,
    so it can never overlap a panel.

    Args:
        fig: Figure that contains DEEP-PSMA image renders.
    Returns:
        None.
    """
    fig.text(1.0, -0.004, CREDIT, ha="right", va="top", fontsize=5.5, color=GREY)  # licence credit (CC BY-NC 4.0)


def place_letters(fig, rows, dx=0.0, dy=0.0):
    """Place panel letters at the top-left of each panel's tight bounding box (tick labels and axis labels included),
    with all letters in a row sharing the same baseline.

    Args:
        fig: Figure (drawn once here to measure text).
        rows: list of rows; each row is a list of (Axes, letter).
        dx, dy: extra offsets (figure fraction) applied to every letter.
    Returns:
        None.
    """
    fig.canvas.draw()  # text extents are only known after a draw
    r = fig.canvas.get_renderer(); inv = fig.transFigure.inverted()  # display -> figure fraction
    for row in rows:
        bbs = [inv.transform(ax.get_tightbbox(r).get_points()) for ax, _ in row]  # [[x0, y0], [x1, y1]] per panel
        top = max(b[1][1] for b in bbs)  # common top for the row
        for (ax, s), b in zip(row, bbs):
            fig.text(b[0][0] + dx, top + dy, s, fontsize=LETTER_PT, fontweight="bold", ha="left", va="bottom")


def lab_in(ax, s, pos="tl", c="white", fs=6.5, bold=False):
    """Small label inside an image tile (e.g. 'PSMA', 'Expert').

    Args:
        ax: image Axes.
        s: text.
        pos: 'tl', 'tr', 'bl' or 'br' corner.
        c: text colour (white on black images).
        fs: font size (pt).
        bold: bold weight.
    Returns:
        None.
    """
    x = 0.05 if pos[1] == "l" else 0.95  # 5% inset from the side
    y = 0.975 if pos[0] == "t" else 0.025  # small inset from top/bottom
    ax.text(x, y, s, transform=ax.transAxes, color=c, fontsize=fs, ha="left" if pos[1] == "l" else "right",
            va="top" if pos[0] == "t" else "bottom", fontweight="bold" if bold else "normal")


# ---------- image handling: crop renders, convert to black background, tile at a common pixel scale ----------
def _runs(mask, gap=0):
    """Runs of True in a 1-D mask, merging runs separated by at most `gap` False samples.

    Args:
        mask: 1-D boolean array.
        gap: largest gap (samples) to bridge.
    Returns:
        list of (start, end) inclusive index pairs.
    """
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    br = np.flatnonzero(np.diff(idx) > gap + 1)  # positions where a run ends
    return list(zip(np.r_[idx[0], idx[br + 1]], np.r_[idx[br], idx[-1]]))


def _load(path):
    """Load a PNG as an RGB uint8 array, compositing any transparency on white.

    Args:
        path: file path.
    Returns:
        (H, W, 3) uint8 array.
    """
    im = Image.open(path)
    if im.mode == "RGBA":  # composite on white so transparent pixels do not become black
        bg = Image.new("RGB", im.size, "white"); bg.paste(im, mask=im.split()[3]); im = bg
    return np.asarray(im.convert("RGB"))


def to_black(arr, sat_max=40):
    """Invert the greyscale part of an inverse-grey MIP (white background) to a black background, keeping the
    coloured contour pixels (green/orange PSMA, cyan/red FDG) unchanged.

    Args:
        arr: (H, W, 3) uint8 RGB.
        sat_max: pixels with channel spread below this are treated as grey (0-255 scale).
    Returns:
        (H, W, 3) uint8 array, black background, bright uptake.
    """
    a = arr.astype(np.int16)
    grey = (a.max(2) - a.min(2)) < sat_max  # achromatic pixels = the MIP itself
    out = arr.copy(); out[grey] = 255 - arr[grey]  # invert only the grey scale
    return out


def mip_pair(pid, src, margin=6):
    """Split a two-panel MIP render (PSMA left, FDG right; contours drawn) into two body crops on black.

    Args:
        pid: patient id (file stem; never printed in figures).
        src: 'expert' or 'harm' (AI) render.
        margin: border kept around the body (px).
    Returns:
        dict tracer -> (image array, (x0, y0) crop origin in the source render, px).
    """
    a = _load(f"drive_sync/mips/{pid}_{src}.png")
    nw = a.min(2) < 235  # anything darker than the white page (body, contours, title)
    half = a.shape[1] // 2
    out = {}
    for tr, (c0, c1) in [("PSMA", (0, half)), ("FDG", (half, a.shape[1]))]:
        sub = nw[:, c0:c1]
        r0, r1 = max(_runs(sub.sum(1) > 3, gap=2), key=lambda t: t[1] - t[0])  # longest row run = body (not title)
        cr = _runs(sub[r0:r1 + 1].sum(0) > 3, gap=2)  # columns that contain body or contour pixels
        x0, x1 = cr[0][0] + c0, cr[-1][1] + c0  # full horizontal extent (arms, labels)
        y0, y1 = max(r0 - margin, 0), min(r1 + margin, a.shape[0] - 1)
        x0, x1 = max(x0 - margin, 0), min(x1 + margin, a.shape[1] - 1)
        out[tr] = (to_black(a[y0:y1 + 1, x0:x1 + 1]), (x0, y0))
    return out


def fused_slices(pid, tr, margin=4):
    """Three coronal fused PET/CT slices (35%, 50%, 65% AP depth) from a three-panel render, cropped to one common
    body box so anatomy stays aligned between slices.

    Args:
        pid: patient id (file stem; never printed in figures).
        tr: 'PSMA' or 'FDG'.
        margin: border kept around the body (px).
    Returns:
        list of three (H, W, 3) uint8 arrays (black background).
    """
    a = _load(f"drive_sync/mips/{pid}_{tr}_fused.png")
    nw = a.min(2) < 200  # the black slice panels (and small titles) on a white page
    cols = [c for c in _runs(nw.sum(0) > 0.25 * a.shape[0]) if c[1] - c[0] > 100]  # three wide panel column runs
    r0, r1 = max(_runs(nw.sum(1) > 0.5 * a.shape[1]), key=lambda t: t[1] - t[0])  # panel rows (titles excluded)
    panels = [a[r0:r1 + 1, c0:c1 + 1] for c0, c1 in cols]
    assert len(panels) == 3, f"expected 3 slice panels, found {len(panels)}"
    body = np.zeros(panels[0].shape[:2], bool)
    for p in panels:  # union of body masks keeps one crop box for all three slices
        h, w = min(p.shape[0], body.shape[0]), min(p.shape[1], body.shape[1])
        body[:h, :w] |= p[:h, :w].max(2) > 30  # any visible CT/PET signal
    ys, xs = np.flatnonzero(body.any(1)), np.flatnonzero(body.any(0))
    y0, y1 = max(ys[0] - margin, 0), min(ys[-1] + margin, body.shape[0] - 1)
    x0, x1 = max(xs[0] - margin, 0), min(xs[-1] + margin, body.shape[1] - 1)
    return [p[y0:y1 + 1, x0:x1 + 1] for p in panels]


def fit_box(imgs, tw, th):
    """Common pixel box for a group of images so they share one pixel scale in tiles of size tw x th.

    Args:
        imgs: list of (H, W, 3) arrays.
        tw, th: tile width and height (in), used only for their aspect ratio.
    Returns:
        (box_w, box_h) in px: at least as large as every image, with aspect tw:th.
    """
    bw, bh = max(i.shape[1] for i in imgs), max(i.shape[0] for i in imgs)  # largest extent in each direction
    if bw / bh < tw / th:
        bw = bh * tw / th  # widen to the tile aspect
    else:
        bh = bw * th / tw  # heighten to the tile aspect
    return bw, bh


def nat_h(imgs, tw):
    """Tile height that matches the group's largest extents at tile width tw (no black padding needed).

    Args:
        imgs: list of (H, W, 3) arrays.
        tw: tile width (in).
    Returns:
        Tile height (in).
    """
    return tw * max(i.shape[0] for i in imgs) / max(i.shape[1] for i in imgs)


def tile(ax, img, bx, valign="top"):
    """Show an image horizontally centred in a black tile of bx = (w, h) px, so tiles sharing bx share a scale.

    Args:
        ax: Axes sized with the same aspect as bx.
        img: (H, W, 3) array.
        bx: (box_w, box_h) px from fit_box.
        valign: 'top' (anatomy aligned at the head) or 'center'.
    Returns:
        (x0, y0): offset (px) of the image's top-left corner inside the tile, for placing annotations.
    """
    bw, bh = bx; ih, iw = img.shape[:2]
    x0 = (bw - iw) / 2  # centre horizontally
    y0 = 0 if valign == "top" else (bh - ih) / 2
    ax.imshow(img, extent=(x0, x0 + iw, y0 + ih, y0), interpolation="antialiased")
    ax.set_xlim(0, bw); ax.set_ylim(bh, 0); ax.set_facecolor("black")  # black fill around the image
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)  # borderless tile
    return x0, y0


def clean_ticks(ax):
    """Remove minor ticks on both axes (log axes otherwise show many unlabelled ticks).

    Args:
        ax: Axes.
    Returns:
        None.
    """
    ax.xaxis.set_minor_locator(NullLocator()); ax.yaxis.set_minor_locator(NullLocator())


def logfmt(v, _pos=None):
    """Plain-number tick label for log axes (0.1, 1, 10, 100, 1,000).

    Args:
        v: tick value.
        _pos: unused (matplotlib formatter signature).
    Returns:
        Label string.
    """
    return f"{v:,.0f}" if v >= 1 else f"{v:g}"


# ---------- data ----------
pipe = {r["patient"]: r for r in map(json.loads, open("drive_sync/cases/pipeline.jsonl"))}  # AI decisions (harmonised)
exp = {c["patient"]: {r["rule"]: r["decision"] for r in c["trace"]} for c in map(json.loads, open("drive_sync/cases/cases_v3.jsonl"))
       if c["source"] == "expert"}  # reference decisions
disc = pd.read_csv("drive_sync/eval/discordance.csv").set_index("patient")  # per-patient measurements, expert/raw/harm
scan = pd.read_csv("drive_sync/eval/deep_psma_scan_metrics_v2.csv")  # per-scan (raw) metrics
les = pd.read_csv("drive_sync/eval/lesion_level.csv")  # lesion-level matched/missed/extra
ev = pd.read_csv("docs/eval_qc.csv")  # Q3 truth + every trigger's review decision
ci = pd.read_csv("docs/ci_table.csv").set_index("metric") if "metric" in pd.read_csv("docs/ci_table.csv").columns else None
RULES = {"TheraP": "TheraP-like", "VISION": "VISION-like", "FDG_screen": "FDG screen"}
ai = {p: {t["rule"]: t["decision"] for t in r["case"]["trace"]} for p, r in pipe.items()}
wrong = ev.set_index("patient")["wrong_decisions"].fillna("") != ""
need = ev.set_index("patient")["V1_needs_review"].astype(bool)
TRIG = [("V0", "No review"), ("V3", "QC rule"), ("M1", "MedGemma M1 (images)"), ("M2", "MedGemma M2 (+ measurements)"),
        ("M3", "MedGemma M3 (+ QC findings)"), ("V3+M3", "QC rule or MedGemma M3")]  # review triggers compared
rev = {v: ev.set_index("patient")[f"{v}_review"].astype(bool) for v, _ in TRIG}
SHORT = {"eligible": "Met", "ineligible": "Not met", "indeterminate": "Indeterminate"}  # display names


def dec_colour(e, a):
    """Colour for an AI decision given the expert (reference) decision.

    Args:
        e: expert decision ('eligible' | 'ineligible' | 'indeterminate').
        a: AI decision.
    Returns:
        (colour, is_discordant): accent for a discordant exclusion, dark grey for a discordant inclusion, ink otherwise.
    """
    if e == a or a == "indeterminate":
        return INK, False  # agreement (indeterminate is a referral, not a discordant decision)
    return (C["excl"], True) if (e == "eligible" and a == "ineligible") else (C["incl"], True)


# ==================================================== Graphical abstract ====================================================
def graphical_abstract():
    """Journal-style visual summary: inputs -> AI segmentation -> eligibility rules -> VLM review -> key results.

    Returns:
        None (writes graphical_abstract.png).
    """
    pid = "train_0033"  # Case C (worked example); shown by letter only
    fh = 2.3
    fig = plt.figure(figsize=(W, fh)); cv = canvas(fig)
    cv.text(0.0, fh - 0.02, "Decision-level evaluation of AI segmentation and vision–language review "
            "for PSMA radioligand therapy selection", fontsize=8.5, fontweight="bold", va="top")
    cv.text(0.0, fh - 0.2, "100 patients with PSMA and FDG PET/CT (DEEP-PSMA). The same quantification and criteria applied to expert and to model outlines",
            fontsize=6.8, color=DARK, va="top")
    top, bot = fh - 0.42, 0.02  # vertical extent of the stage frames (in)
    sws, gap = [1.15, 1.15, 0.98, 1.02], 0.15  # stage widths and inter-stage gap (in)
    xs = list(np.cumsum([0] + [w_ + gap for w_ in sws[:-1]]))  # stage left edges
    heads = ["Input", "AI segmentation", "Trial criteria", "VLM review"]
    subs = ["PSMA and FDG PET/CT", "LesionTracer, zero-shot,\nharmonised", "Same software applied\nto model and\nexpert outlines",
            "MedGemma 26B,\naccept / flag per tracer"]
    for x, sw, h, s in zip(xs, sws, heads, subs):
        box(cv, x, bot, sw, top - bot)  # stage frame
        cv.text(x + 0.05, top - 0.05, h, fontsize=7, fontweight="bold", va="top")
        cv.text(x + 0.05, top - 0.2, s, fontsize=6.1, color=DARK, va="top", linespacing=1.15)
    for x, sw in zip(xs[:-1], sws[:-1]):
        arrow(cv, (x + sw + 0.02, (top + bot) / 2), (x + sw + gap - 0.02, (top + bot) / 2))  # plain flow arrows
    tw = (sws[0] - 0.12) / 2  # two tiles per image stage (in)
    # stage 1: fused coronal slices (50% depth), PSMA and FDG
    sl = [fused_slices(pid, t)[1] for t in ("PSMA", "FDG")]
    th = min(nat_h(sl, tw), top - bot - 0.5)  # as tall as the stage allows
    bx = fit_box(sl, tw, th)
    for j, (img, t) in enumerate(zip(sl, ("PSMA", "FDG"))):
        ax = axes_in(fig, xs[0] + 0.05 + j * (tw + 0.02), (bot + top - 0.45 - th) / 2, tw, th); tile(ax, img, bx, "center"); lab_in(ax, t, fs=5.8)
    # stage 2: AI contours on MIPs
    mp = mip_pair(pid, "harm"); im2 = [mp[t][0] for t in ("PSMA", "FDG")]
    th = min(nat_h(im2, tw), top - bot - 0.5)
    bx = fit_box(im2, tw, th)
    for j, (img, t) in enumerate(zip(im2, ("PSMA", "FDG"))):
        ax = axes_in(fig, xs[1] + 0.05 + j * (tw + 0.02), (bot + top - 0.45 - th) / 2, tw, th); tile(ax, img, bx, "center"); lab_in(ax, t, fs=5.8)
    # stage 3: the three rules and what they are applied to
    for k, r in enumerate(["TheraP", "VISION", "FDG screen"]):
        cv.text(xs[2] + 0.05, top - 0.6 - k * 0.2, r, fontsize=6.6, fontweight="bold", va="top")
    cv.text(xs[2] + 0.05, bot + 0.07, "AI outlines →\nAI-outline results;\nexpert outlines →\nexpert-outline results", fontsize=6, color=DARK,
            va="bottom", linespacing=1.15)
    # stage 4: the three input arms
    for k, (m, d) in enumerate([("M1", "images"), ("M2", "+ measurements"), ("M3", "+ QC findings")]):
        y = top - 0.6 - k * 0.2
        cv.text(xs[3] + 0.05, y, m, fontsize=6.6, fontweight="bold", va="top")
        cv.text(xs[3] + 0.3, y, d, fontsize=6.1, color=DARK, va="top")
    cv.text(xs[3] + 0.05, bot + 0.07, "Also writes the report,\nchecked by an\nautomated checker", fontsize=6, color=DARK, va="bottom", linespacing=1.15)
    # key results panel (2 columns x 3 rows)
    rx = xs[3] + sws[3] + gap; rw = W - rx
    arrow(cv, (xs[3] + sws[3] + 0.02, (top + bot) / 2), (rx - 0.02, (top + bot) / 2))
    box(cv, rx, bot, rw, top - bot, ec=INK, lw=0.75)
    cv.text(rx + 0.07, top - 0.05, "Works", fontsize=7, fontweight="bold", va="top")
    cv.text(rx + 0.07 + (rw - 0.1) / 2, top - 0.05, "Does not work", fontsize=7, fontweight="bold", va="top", color=ACC)
    n_wrong = int(wrong.sum())  # patients with >= 1 decision discordant with the reference
    # two columns: left = where AI works, right = where it does not (row-major order alternates the columns)
    res = [(f"{disc.dice_harm_PSMA.median():.2f} / {disc.dice_harm_FDG.median():.2f}", "median Dice,\nPSMA / FDG", INK),
           (f"{n_wrong} / 100", "patients with ≥ 1\ndiscordant criterion result", ACC),
           ("> 90%", "PSMA lesions > 1 mL\ndetected", INK),
           ("< 50%", "lesions < 0.5 mL\ndetected", ACC),
           ("100%", "criterion results restated\ncorrectly in reports", INK),
           ("Chance", "detection of discordant\noutputs by VLM review", ACC)]
    cwr = (rw - 0.1) / 2  # results column width (in)
    for k, (big, small, col) in enumerate(res):
        x = rx + 0.07 + (k % 2) * cwr; y = top - 0.3 - (k // 2) * 0.5  # row-major 2-column grid
        cv.text(x, y, big, fontsize=9, fontweight="bold", color=col, va="top")
        cv.text(x, y - 0.16, small, fontsize=5.9, color=DARK, va="top", linespacing=1.1)
    credit(fig)  # stages 1-2 show DEEP-PSMA images
    save(fig, "graphical_abstract")


# ==================================================== Fig 1: the pipeline on one worked patient ====================================================
def fig_pipeline():
    """Fig 1: the automated pipeline step by step on Case C (a), and its evaluation against the expert outlines (b).

    Returns:
        None (writes fig1_pipeline.png).
    """
    pid = "train_0033"  # Case C
    fh = 4.85
    fig = plt.figure(figsize=(W, fh)); cv = canvas(fig)
    # ---- a: five steps ----
    top, bot = fh - 0.02, fh - 2.42  # frame extent (in)
    cw, g = 1.3, (W - 5 * 1.3) / 4  # column width and gap (in)
    xs = [i * (cw + g) for i in range(5)]
    heads = ["1  Input", "2  AI segmentation", "3  Quantification", "4  Trial criteria", "5  VLM review"]
    for x, t in zip(xs, heads):
        box(cv, x, bot, cw, top - bot)  # step frame
        cv.text(x + 0.06, top - 0.06, t, fontsize=7, fontweight="bold", va="top")
        cv.plot([x, x + cw], [top - 0.25] * 2, color=DARK, lw=0.5)  # header rule
    for x in xs[:-1]:
        arrow(cv, (x + cw + 0.01, (top + bot) / 2), (x + cw + g - 0.01, (top + bot) / 2))  # step arrows
    letter_at(fig, -0.16, fh, "a")
    tw = 0.6  # image tile width (in)
    cap_y = bot + 0.07  # caption baseline
    ylo, yhi = bot + 0.45, top - 0.32  # vertical room for the tiles
    # 1 input: fused coronal slices (50% depth)
    sl = [fused_slices(pid, t)[1] for t in ("PSMA", "FDG")]
    th = min(nat_h(sl, tw), yhi - ylo); bx = fit_box(sl, tw, th)
    for j, (img, t) in enumerate(zip(sl, ("PSMA", "FDG"))):
        ax = axes_in(fig, xs[0] + 0.04 + j * (tw + 0.02), (ylo + yhi - th) / 2, tw, th); tile(ax, img, bx, "center"); lab_in(ax, t, fs=6)
    cv.text(xs[0] + cw / 2, cap_y, "PET/CT, coronal slice\n(50% anteroposterior depth)", ha="center", va="bottom", fontsize=6.2, color=DARK)
    # 2 segmentation: AI contours on MIPs
    mp = mip_pair(pid, "harm"); im2 = [mp[t][0] for t in ("PSMA", "FDG")]
    th = min(nat_h(im2, tw), yhi - ylo); bx = fit_box(im2, tw, th)
    for j, (img, t) in enumerate(zip(im2, ("PSMA", "FDG"))):
        ax = axes_in(fig, xs[1] + 0.04 + j * (tw + 0.02), (ylo + yhi - th) / 2, tw, th); tile(ax, img, bx, "center"); lab_in(ax, t, fs=6)
    cv.text(xs[1] + cw / 2, cap_y, "LesionTracer contours on MIP\n(red: FDG+/PSMA− region)", ha="center", va="bottom", fontsize=6.2, color=DARK)
    # 3 quantification: label left, value right
    meas = [("PSMA lesions", "8"), ("PSMA SUVmax", "29.3"), ("Lowest target SUVmax", "10.6"), ("Lesions ≤ liver SUVmean", "0"),
            ("FDG lesions", "9"), ("FDG+/PSMA−", "4.64 mL")]
    for k, (l, v) in enumerate(meas):
        y = top - 0.4 - k * 0.24
        hi = "mL" in v  # the value that drives the discordant decisions
        cv.text(xs[2] + 0.07, y, l, fontsize=6.5, va="top", color=ACC if hi else INK)
        cv.text(xs[2] + cw - 0.07, y, v, fontsize=6.5, va="top", ha="right", fontweight="bold" if hi else "normal", color=ACC if hi else INK)
    cv.text(xs[2] + cw / 2, cap_y, "SUVbw; targets ≥ 10 mm; FDG\nmapped to PSMA space (rigid),\n10 mm margin", ha="center", va="bottom",
            fontsize=6.2, color=DARK, linespacing=1.1)
    # 4 rules: criterion lines ('met' / 'not met') and the decision
    rules = [("TheraP", ["SUVmax ≥ 20: met", "Target SUVmax ≥ 10: met", "FDG+/PSMA− < 1 mL: not met"], "Not met"),
             ("VISION", ["≥ 1 measurable lesion: met", "No lesion ≤ liver: met"], "Met"),
             ("FDG screen", ["FDG+/PSMA− < 1 mL: not met"], "Not met")]
    y = top - 0.38
    for r, crit, d in rules:
        cv.text(xs[3] + 0.07, y, r, fontsize=6.6, fontweight="bold", va="top")
        cv.text(xs[3] + cw - 0.07, y, d, fontsize=6.4, va="top", ha="right", fontweight="bold")
        for k, cr in enumerate(crit):
            cv.text(xs[3] + 0.07, y - 0.15 - k * 0.135, cr, fontsize=6, va="top", color=DARK)
        y -= 0.22 + 0.135 * len(crit)  # next rule block
    cv.text(xs[3] + cw / 2, cap_y, "Fixed criteria; not\nassessable → indeterminate", ha="center", va="bottom", fontsize=6.2, color=DARK)
    # 5 review
    x5 = xs[4] + 0.07
    cv.text(x5, top - 0.38, "QC rule", fontsize=6.6, fontweight="bold", va="top")
    cv.text(x5, top - 0.53, "No flag (unexplained\nuptake < 5 mL)", fontsize=6, va="top", color=DARK, linespacing=1.15)
    cv.text(x5, top - 0.88, "MedGemma 26B", fontsize=6.6, fontweight="bold", va="top")
    quote = "“FDG QC: accept” (reason: “the segmentation correctly identifies discordant lesions that impact eligibility criteria”)"
    cv.text(x5, top - 1.03, textwrap.fill(quote, 27), fontsize=6, style="italic", va="top", color=DARK, linespacing=1.2)
    cv.text(x5, top - 1.75, "Outcome", fontsize=6.6, fontweight="bold", va="top")
    cv.text(x5, top - 1.9, "No review requested;\noutputs not flagged", fontsize=6, va="top", color=DARK, linespacing=1.15)
    cv.text(xs[4] + cw / 2, cap_y, "Report written by MedGemma,\nchecked automatically", ha="center", va="bottom", fontsize=6.2, color=DARK)
    # ---- b: evaluation against expert outlines ----
    yb = bot - 0.16  # top of panel b
    letter_at(fig, -0.16, yb, "b")
    cv.text(0.0, yb - 0.01, "Evaluation against the expert outlines (not available to the pipeline)", fontsize=7, fontweight="bold", va="top")
    tw2 = 0.98
    e_im, a_im = mip_pair(pid, "expert")["FDG"], mip_pair(pid, "harm")["FDG"]
    th2 = min(nat_h([e_im[0], a_im[0]], tw2), yb - 0.28)
    bx = fit_box([e_im[0], a_im[0]], tw2, th2)
    for j, ((img, org), t) in enumerate([(e_im, "Expert"), (a_im, "AI")]):
        ax = axes_in(fig, j * (tw2 + 0.03), yb - 0.25 - th2, tw2, th2); x0, y0 = tile(ax, img, bx)
        lab_in(ax, "FDG", fs=6.2); lab_in(ax, t, "bl", fs=6.2)
        if t == "AI":  # arrow to the two added FDG foci (F5/F6 at ~(845, 409) px in the source render)
            fx, fy = 845 - org[0] + x0, 409 - org[1] + y0
            ax.annotate("", xy=(fx + 12, fy + 4), xytext=(fx + 75, fy + 55),
                        arrowprops=dict(arrowstyle="-|>", color="white", lw=0.7, mutation_scale=5, shrinkA=0, shrinkB=0))
    rows = [("", "Expert outlines", "AI outlines", ""),
            ("FDG+/PSMA− volume", "0.0 mL", "4.64 mL", "Two additional FDG foci"),
            ("Lesions ≤ liver SUVmean", "3", "0", "Faint lesions not segmented"),
            ("FDG screen", "Met", "Not met", "Negative only on model"),
            ("VISION", "Not met", "Met", "Positive only on model"),
            ("TheraP", "Not met", "Not met", "Concordant")]
    tx = [2.3, 3.72, 4.72, 5.68]  # table column x (in)
    rp = 0.25  # row pitch (in)
    ty0 = yb - 0.45
    cv.plot([tx[0], W], [ty0 + 0.1] * 2, color=INK, lw=0.6)  # top rule
    for k, r in enumerate(rows):
        y = ty0 - k * rp
        for j, v in enumerate(r):
            col = C["excl"] if v == "Negative only on AI" else C["incl"] if v == "Positive only on AI" else INK
            cv.text(tx[j], y, v, fontsize=6.6, va="top", color=col, fontweight="bold" if (k == 0 or col != INK) else "normal")
        if k == 0:
            cv.plot([tx[0], W], [y - 0.16] * 2, color=INK, lw=0.4)  # header rule
    yend = ty0 - 5 * rp - 0.16
    cv.plot([tx[0], W], [yend] * 2, color=INK, lw=0.6)  # bottom rule
    cv.text(tx[0], yend - 0.1, f"FDG Dice {disc.loc[pid, 'dice_harm_FDG']:.2f}. Two of three criterion results differ from the\n"
            "expert-outline results. Neither the QC rule nor MedGemma requested review.", fontsize=6.4, va="top", color=DARK, linespacing=1.2)
    credit(fig)  # fused slices and MIPs from DEEP-PSMA
    save(fig, "fig1_pipeline")


# ==================================================== Fig 2: design + cohort ====================================================
def fig1():
    """Fig 2: a study design (expert and AI outlines through one rule engine; VLM review branch); b expert disease
    burden; c reference (rule-derived) eligibility.

    Returns:
        None (writes fig2_design.png).
    """
    fh = 4.8
    fig = plt.figure(figsize=(W, fh)); cv = canvas(fig)
    cws = [1.0, 1.3, 1.45, 1.2, 1.3]  # column widths (in): input, outlines, rule engine, decisions, comparison
    g = (W - sum(cws)) / 4  # equal gaps fill the double-column width
    xs = list(np.cumsum([0] + [w_ + g for w_ in cws[:-1]]))  # column left edges (in)

    def node(x, y, w, h, title, body, ec=DARK, lw=0.6, ls="-"):
        """Rectangular node: bold title plus plain body lines, the block centred vertically and horizontally.

        Args:
            x, y: lower-left corner (in).
            w, h: width and height (in).
            title: first line (bold).
            body: remaining lines ('\n'-separated).
            ec, lw, ls: edge colour, width (pt) and line style (dashed marks the reference arm).
        Returns:
            None.
        """
        box(cv, x, y, w, h, ec=ec, lw=lw, ls=ls, fc="white", z=1)
        blk = 0.14 + 0.105 * (body.count("\n") + 1)  # block height: title line plus body lines (in)
        top = y + h / 2 + blk / 2  # top of the centred text block
        cv.text(x + w / 2, top, title, ha="center", va="top", fontsize=6.8, fontweight="bold", zorder=2)
        cv.text(x + w / 2, top - 0.15, body, ha="center", va="top", fontsize=6.2, color=DARK, linespacing=1.2, zorder=2)

    def mid(i):
        """Horizontal centre of column i (in)."""
        return xs[i] + cws[i] / 2

    dash = (0, (3, 2))  # dashed frame = expert-outline arm (evaluation only)
    h = 0.56  # node height of every row (in)
    yE = fh - 0.12 - h  # top row: expert-outline arm (comparator)
    yA = yE - 0.16 - h  # middle row: automated pipeline on AI outlines
    yR = yA - 0.42 - h  # bottom row: review by AI model 2 and the QC rule
    hEA = yE + h - yA  # height of nodes spanning the expert and AI rows
    letter_at(fig, -0.16, fh, "a")
    # ---- pipeline and comparator: numbered steps match Methods Steps 1-5 ----
    node(xs[0], yA, cws[0], hEA, "(1) PET/CT", "PSMA and FDG,\n100 patients\n(DEEP-PSMA)")
    node(xs[1], yE, cws[1], h, "Expert outlines", "SUV threshold; physiological\nuptake removed", ec=GREY, ls=dash)
    node(xs[1], yA, cws[1], h, "(2) AI model 1", "LesionTracer, zero-shot;\nharmonised AI outlines")
    node(xs[2], yA, cws[2], hEA, "Same software, both arms", "(3) quantification\n(4) PET-only, simplified\ntrial-like criteria:\nTheraP-like, VISION-like,\nFDG screen", ec=INK, lw=0.9)
    node(xs[3], yE, cws[3], h, "Expert-outline results", "comparator,\nnot ground truth", ec=GREY, ls=dash)
    node(xs[3], yA, cws[3], h, "AI-outline results", "met / not met /\nindeterminate")
    node(xs[4], yA, cws[4], hEA, "Agreement", "per criterion: Cohen's κ;\ndirection of discordance;\ndistance to cut-off", ec=INK, lw=0.9)
    for y in (yE + h / 2, yA + h / 2):  # identical flow in both arms
        arrow(cv, (xs[0] + cws[0], y), (xs[1], y))  # images -> outlines
        arrow(cv, (xs[1] + cws[1], y), (xs[2], y))  # outlines -> shared software
        arrow(cv, (xs[2] + cws[2], y), (xs[3], y))  # software -> criterion results
        arrow(cv, (xs[3] + cws[3], y), (xs[4], y))  # results -> agreement
    # ---- review row: AI model 2 and the non-AI comparator, fed by the AI arm only ----
    node(xs[1], yR, cws[1], h, "QC rule (non-AI)", "unexplained uptake;\nindeterminate; no lesion")
    node(xs[2], yR, cws[2], h, "(5) AI model 2: MedGemma 2", "zero-shot; MIPs with AI contours\nM1 images; M2 + measurements;\nM3 + QC findings")
    node(xs[3], yR, cws[3], h, "Review output", "accept / flag per tracer;\nwritten report")
    node(xs[4], yR, cws[4], h, "Review evaluation", "flags vs discordant patients;\nreport vs its inputs")
    arrow(cv, (xs[1] + cws[1], yR + h / 2), (xs[2], yR + h / 2))  # QC findings -> MedGemma (M3)
    arrow(cv, (xs[2] + cws[2], yR + h / 2), (xs[3], yR + h / 2))  # MedGemma -> output
    arrow(cv, (xs[3] + cws[3], yR + h / 2), (xs[4], yR + h / 2))  # output -> evaluation
    arrow(cv, (mid(1), yA), (mid(1), yR + h))  # AI outlines -> QC rule
    arrow(cv, (mid(2), yA), (mid(2), yR + h))  # measurements and results -> MedGemma
    cv.text(mid(2) + 0.05, (yA + yR + h) / 2, "MIPs, measurements,\ncriterion results", fontsize=6, color=DARK, va="center", linespacing=1.1)
    arrow(cv, (mid(4), yA), (mid(4), yR + h))  # discordance defines the review target
    cv.text(mid(4) + 0.05, (yA + yR + h) / 2, "discordant patients\n= review target", fontsize=6, color=DARK, va="center", linespacing=1.1)
    # ---- key to the frame styles ----
    yk = yR - 0.2
    cv.plot([0, 0.3], [yk, yk], color=DARK, lw=0.6)  # solid sample
    cv.text(0.36, yk, "automated pipeline (no expert input)", fontsize=6.1, color=DARK, va="center")
    cv.plot([2.45, 2.75], [yk, yk], color=GREY, lw=0.6, ls=dash)  # dashed sample
    cv.text(2.81, yk, "expert-outline arm (evaluation only); a comparator, not ground truth", fontsize=6.1, color=DARK, va="center")
    # b: disease burden (expert outlines)
    b = axes_in(fig, 0.42, 0.33, 2.95, 1.15)
    bins = np.linspace(-1, 4, 26)  # log10 mL bins
    for col, lab, c in [("expert_psma_ttb_ml", "PSMA", C["psma"]), ("expert_fdg_ttb_ml", "FDG", C["fdg"])]:
        v = np.log10(disc[col].clip(lower=0.1))
        b.hist(v, bins=bins, histtype="step", color=c, lw=0.9, label=f"{lab} (median {disc[col].median():.0f} mL)")
    b.set_xticks([-1, 0, 1, 2, 3, 4], ["0.1", "1", "10", "100", "1,000", "10,000"])
    b.set_xlabel("Total tumour volume, expert outlines (mL)"); b.set_ylabel("Patients (n)")
    b.legend(loc="upper left", handles=[Line2D([], [], color=C["psma"], lw=0.9), Line2D([], [], color=C["fdg"], lw=0.9)],
             labels=[f"PSMA (median {disc.expert_psma_ttb_ml.median():.0f} mL)", f"FDG (median {disc.expert_fdg_ttb_ml.median():.0f} mL)"])
    # c: expert eligibility
    c = axes_in(fig, 4.4, 0.33, 2.6, 1.15)
    ne = [sum(exp[p][r] == "eligible" for p in exp) for r in RULES]
    c.barh(range(3), ne, color=DARK, height=0.55, label="Criterion met"); c.barh(range(3), [100 - x for x in ne], left=ne, color=LIGHT, height=0.55, label="Not met")
    for i, x in enumerate(ne):
        c.text(x / 2, i, str(x), ha="center", va="center", color="white", fontsize=6.5)  # eligible count
        c.text(x + (100 - x) / 2, i, str(100 - x), ha="center", va="center", fontsize=6.5)  # not eligible count
    c.set_yticks(range(3), list(RULES.values())); c.invert_yaxis(); c.set_xlim(0, 100); c.set_xlabel("Patients, criterion met on expert outlines (n)")
    c.tick_params(axis="y", length=0)
    c.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, borderaxespad=0.1)
    place_letters(fig, [[(b, "b"), (c, "c")]])
    save(fig, "fig2_design")


# ==================================================== Fig 3: segmentation ====================================================
def fig2(part: str = "main"):
    """Segmentation figure, drawn as two figures so the main text carries only four panels.

    main (Fig. 4, fig3_test1_segmentation.png): Dice before/after harmonisation; detection by lesion size;
        Bland-Altman of FDG+/PSMA- volume; false-positive volume by anatomical site.
    supp (Supplementary Fig. S1, figS1_segmentation_supp.png): total volume scatter; Bland-Altman of PSMA and FDG
        total volume; Bland-Altman of patient SUVmax.

    Args:
        part: "main" or "supp".
    Returns:
        None (writes the PNG).
    """
    fig = plt.figure(figsize=(W, 2.15))  # one row of four panels
    junk = plt.figure()  # panels not shown in this part are drawn here and discarded (keeps one drawing path)
    pos = ({"a": (0.38, 0.42, 1.25, 1.45), "b": (2.08, 0.42, 1.3, 1.45), "g": (3.88, 0.42, 1.3, 1.45), "d": (6.05, 0.42, 1.0, 1.45)}
           if part == "main" else
           {"c": (0.45, 0.42, 1.3, 1.45), "e": (2.2, 0.42, 1.3, 1.45), "f": (3.95, 0.42, 1.3, 1.45), "h": (5.7, 0.42, 1.3, 1.45)})
    ax_for = lambda k: axes_in(fig, *pos[k]) if k in pos else junk.add_axes([0.1, 0.1, 0.8, 0.8])  # real or discarded axes
    a, b, c, d = ax_for("a"), ax_for("b"), ax_for("c"), ax_for("d")
    rng = np.random.default_rng(42)  # jitter seed (AGENTS.md rule 7)
    for j, tr in enumerate(["PSMA", "FDG"]):
        r, h = disc[f"dice_raw_{tr}"], disc[f"dice_harm_{tr}"]
        x0, x1 = j * 2.3, j * 2.3 + 1  # raw / harmonised positions
        for u, v in zip(r, h):
            a.plot([x0, x1], [u, v], color=FAINT, lw=0.3, zorder=1)  # paired line per patient
        a.scatter(x0 + rng.uniform(-0.12, 0.12, len(r)), r, s=2.5, color=C["raw"], zorder=2, lw=0)  # raw: light grey
        a.scatter(x1 + rng.uniform(-0.12, 0.12, len(h)), h, s=2.5, color=C[tr.lower()], zorder=2, lw=0)
        for x, v in [(x0, r), (x1, h)]:
            a.plot([x - 0.28, x + 0.28], [v.median()] * 2, color=INK, lw=1.0, zorder=3)  # median bar
        a.text((x0 + x1) / 2, 1.07, tr, ha="center", va="bottom", fontsize=6.8)
    a.set_xticks([0, 1, 2.3, 3.3], ["Raw", "Harm.", "Raw", "Harm."]); a.set_ylim(0, 1.05); a.set_xlim(-0.5, 3.8)
    a.set_yticks([0, .25, .5, .75, 1], ["0", "0.25", "0.50", "0.75", "1"]); a.set_ylabel("Dice coefficient per patient")
    # b: detection by lesion size, Wilson CIs
    e = les[les.source == "expert_vs_harm"].copy()  # expert lesions matched or missed by the harmonised model
    bins = [0, 0.1, 0.5, 1, 5, 10, 1e9]; labs = ["<0.1", "0.1–0.5", "0.5–1", "1–5", "5–10", ">10"]
    e["bin"] = pd.cut(e.vol_ml, bins, labels=labs, right=False)
    for k, tr in enumerate(["PSMA", "FDG"]):
        g = e[e.tracer == tr].groupby("bin", observed=False).status.apply(lambda s: (s == "matched").mean())
        n = e[e.tracer == tr].groupby("bin", observed=False).size()
        lo, hi = map(np.array, zip(*[wilson(int(round(p * m)), m) if m else (np.nan, np.nan) for p, m in zip(g, n)]))
        xx = np.arange(len(labs)) + (k - 0.5) * 0.16  # small dodge so CIs do not overlap
        col = C[tr.lower()]
        b.errorbar(xx, g.values, yerr=[g.values - lo, hi - g.values], fmt="o-" if tr == "PSMA" else "s--", ms=2.5, lw=0.75, elinewidth=0.6, capsize=0,
                   color=col, mec=col, label=tr)
    b.set_xticks(range(len(labs)), labs, rotation=45, ha="right", rotation_mode="anchor")
    b.set_xlabel("Expert lesion volume (mL)"); b.set_ylabel("Lesions detected")
    b.set_ylim(0, 1.02); b.yaxis.set_major_formatter(PercentFormatter(1)); b.legend(loc="lower right")
    # c: total tumour volume agreement
    for tr in ["psma", "fdg"]:
        x, y = disc[f"expert_{tr}_ttb_ml"].clip(lower=0.05), disc[f"harm_{tr}_ttb_ml"].clip(lower=0.05)
        c.scatter(x, y, s=3 if tr == "psma" else 4, color=C[tr], alpha=0.85, lw=0, marker="o" if tr == "psma" else "^",
                  label=tr.upper())  # marker shape separates the tracers as well as the accent
    c.plot([0.05, 2e4], [0.05, 2e4], color=GREY, lw=0.6, ls="--", zorder=0)  # identity line
    c.set_xscale("log"); c.set_yscale("log"); clean_ticks(c)
    tk = [0.1, 10, 1000]  # sparse ticks keep labels legible
    c.xaxis.set_major_locator(FixedLocator(tk)); c.yaxis.set_major_locator(FixedLocator(tk))
    c.xaxis.set_major_formatter(FuncFormatter(logfmt)); c.yaxis.set_major_formatter(FuncFormatter(logfmt))
    c.set_xlim(0.03, 3e4); c.set_ylim(0.03, 3e4)
    c.set_xlabel("Expert volume (mL)"); c.set_ylabel("AI volume (mL)"); c.legend(loc="upper left", handletextpad=0.1, markerscale=1.5)
    rho = disc[["expert_psma_ttb_ml", "harm_psma_ttb_ml"]].corr("spearman").iloc[0, 1]
    c.text(0.97, 0.05, f"PSMA ρ = {rho:.2f}", transform=c.transAxes, ha="right", fontsize=6.3)
    # d: extra regions by organ
    fo = pd.read_csv("docs/fp_by_organ.csv"); fo = fo[(fo.FDG + fo.PSMA) > 0].copy()
    fo["region"] = fo.region.str.replace(r"outside TS organs.*", "Soft tissue/nodes", regex=True).str.capitalize()
    fo = fo.assign(tot=fo.FDG + fo.PSMA).sort_values("tot", ascending=True)
    yy = np.arange(len(fo))  # one row per region; PSMA and FDG side by side (each tracer sums to 100%, so not stacked)
    d.barh(yy + 0.2, fo.PSMA, color=C["psma"], height=0.38, label="PSMA"); d.barh(yy - 0.2, fo.FDG, color=C["fdg"], height=0.38, label="FDG")
    d.set_yticks(yy, fo.region)
    d.set_xlabel("Share of false-positive volume (%)"); d.legend(loc="lower right"); d.tick_params(axis="y", length=0)
    # e-h: Bland-Altman plots (same formulas as scripts/evaluation/paper_metrics.py: bias = mean difference, LoA = bias +/- 1.96 SD)
    ba = [ax_for("e"), ax_for("f"), ax_for("g"), ax_for("h")]  # Bland-Altman panels: PSMA, FDG, FDG+/PSMA-, SUVmax

    def ba_lines(ax, dd, col, log_scale, ls="--"):
        """Draw bias (solid) and 95% limits of agreement (dashed) for differences dd.

        Args:
            ax: Axes.
            dd: differences (log10 ratio if log_scale, else mL).
            col: line colour.
            log_scale: if True lines are drawn at 10**value (ratio axis).
            ls: line style for the limits.
        Returns:
            (bias, lo, hi) on the plotted scale.
        """
        m, s = dd.mean(), dd.std(ddof=1)  # bias and SD of the differences
        vals = [m, m - 1.96 * s, m + 1.96 * s]  # bias and limits of agreement
        vals = [10 ** v for v in vals] if log_scale else vals  # back-transform to ratios
        for v, style in zip(vals, ["-", ls, ls]):
            ax.axhline(v, color=col, lw=0.7 if style == "-" else 0.6, ls=style, zorder=1)
        return vals

    for k, tr in enumerate(["psma", "fdg"]):  # e, f: total tumour volume on the ratio scale (volumes are skewed)
        ax = ba[k]
        ex, ah = disc[f"expert_{tr}_ttb_ml"], disc[f"harm_{tr}_ttb_ml"]
        ok = (ex > 0) & (ah > 0)  # log scale: patients with an empty AI segmentation are excluded (3 FDG scans)
        gm = np.sqrt(ex[ok] * ah[ok])  # geometric mean of the two volumes (x axis)
        ax.scatter(gm, ah[ok] / ex[ok], s=4, color=C[tr], lw=0, alpha=0.85, marker="o" if tr == "psma" else "^", zorder=2)
        v = ba_lines(ax, np.log10(ah[ok] / ex[ok]), INK, True)
        ax.axhline(1, color=GREY, lw=0.5, ls=":", zorder=0)  # no difference
        ax.set_xscale("log"); ax.set_yscale("log"); clean_ticks(ax)
        ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000])); ax.xaxis.set_major_formatter(FuncFormatter(logfmt))
        ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4])); ax.yaxis.set_major_formatter(FuncFormatter(lambda u, _p: f"{u:g}"))
        ax.set_ylim(0.15, 6); ax.set_xlim(1, 5000)
        ax.set_xlabel(f"Mean {tr.upper()} volume (mL, geometric)"); ax.set_ylabel("AI / expert volume")
        ax.text(0.97, 0.97, f"{tr.upper()}\nbias {v[0]:.2f}\nLoA {v[1]:.2f}–{v[2]:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=5.8)
    ax = ba[2]  # g: FDG+/PSMA- volume, absolute scale (many zeros preclude a log scale)
    e10, m10 = disc.expert_discordant_ml_m10, disc.harm_discordant_ml_m10
    ax.scatter(((e10 + m10) / 2).clip(lower=0.01), m10 - e10, s=4, color=C["fdg"], lw=0, alpha=0.85, zorder=2)
    v = ba_lines(ax, (m10 - e10).to_numpy(), INK, False)
    ax.axhline(0, color=GREY, lw=0.5, ls=":", zorder=0)
    ax.set_xscale("log"); clean_ticks(ax)
    ax.xaxis.set_major_locator(FixedLocator([0.01, 1, 100])); ax.xaxis.set_major_formatter(FuncFormatter(lambda u, _p: "≤0.01" if u <= 0.01 else logfmt(u)))
    ax.set_xlim(0.007, 700); ax.set_ylim(-30, 80)
    ax.set_xlabel("Mean FDG+/PSMA− volume (mL)"); ax.set_ylabel("AI − expert (mL)")
    ax.text(0.03, 0.97, f"bias {v[0]:.1f} mL\nLoA {v[1]:.1f} to {v[2]:.1f}", transform=ax.transAxes, ha="left", va="top", fontsize=5.8)  # empty top-left corner
    ax = ba[3]  # h: patient SUVmax (hottest lesion), ratio scale, both tracers
    eh, ah_ = les[les.source == "expert_vs_harm"], les[les.source == "harm"]  # expert lesions / AI lesions
    for tr in ["PSMA", "FDG"]:
        se, sa = eh[eh.tracer == tr].groupby("patient").suvmax.max(), ah_[ah_.tracer == tr].groupby("patient").suvmax.max()
        bth = se.index.intersection(sa.index)  # patients with lesions on both sides
        se, sa = se[bth], sa[bth]
        ax.scatter(np.sqrt(se * sa), sa / se, s=4, color=C[tr.lower()], lw=0, alpha=0.85, marker="o" if tr == "PSMA" else "^", zorder=2, label=tr)
        ba_lines(ax, np.log10(sa / se).to_numpy(), C[tr.lower()], True, ls="--" if tr == "PSMA" else ":")
    ax.set_xscale("log"); ax.set_yscale("log"); clean_ticks(ax)
    ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100])); ax.xaxis.set_major_formatter(FuncFormatter(logfmt))
    ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4])); ax.yaxis.set_major_formatter(FuncFormatter(lambda u, _p: f"{u:g}"))
    ax.set_ylim(0.15, 6); ax.set_xlim(3, 200)
    ax.set_xlabel("Mean SUVmax (g/mL, geometric)"); ax.set_ylabel("AI / expert SUVmax"); ax.legend(loc="lower right", markerscale=1.5)  # lower right is free of points
    plt.close(junk)  # discard the panels of the other part
    if part == "main":
        place_letters(fig, [[(a, "a"), (b, "b"), (ba[2], "c"), (d, "d")]])
        save(fig, "fig3_test1_segmentation")
    else:
        place_letters(fig, [[(c, "a"), (ba[0], "b"), (ba[1], "c"), (ba[3], "d")]])
        save(fig, "figS1_segmentation_supp")


# ==================================================== Fig 5: eligibility decisions ====================================================
def fig3():
    """Fig 5 (eligibility decisions): a expert vs AI decision matrices; b FDG+/PSMA− volume, AI vs expert, around
    the 1 mL cut-off; c discordant decisions by direction with and without the AI's extra regions; d Case C images.

    Returns:
        None (writes fig5_test1_decisions.png).
    """
    fh = 4.3
    fig = plt.figure(figsize=(W, fh))
    cats = ["eligible", "ineligible", "indeterminate"]
    mats = []
    for k, (r, name) in enumerate(RULES.items()):
        ax = axes_in(fig, 0.72 + k * 2.2, 2.62, 1.55, 1.25); mats.append(ax)
        m = np.array([[sum(exp[p][r] == e and ai[p][r] == a for p in exp) for a in cats] for e in cats[:2]])
        for i in range(2):
            for j in range(3):
                e, a_ = cats[i], cats[j]
                base = LIGHT if e == a_ else (C["excl"] if (e == "eligible" and a_ == "ineligible") else C["incl"] if a_ == "eligible" else None)
                rgb = matplotlib.colors.to_rgb(base) if base else np.ones(3)  # one fixed fill per category (no count tint)
                ax.add_patch(Rectangle((j, i), 1, 1, fc=rgb, ec="white" if base else LIGHT, lw=0.6 if base else 0.4))
                dark = base is not None and base != LIGHT  # white text on the accent and dark-grey cells
                ax.text(j + 0.5, i + 0.5, m[i, j], ha="center", va="center", fontsize=7.5, color="white" if dark else INK)
        ax.set_xlim(0, 3); ax.set_ylim(2, 0)
        ax.set_xticks([0.5, 1.5, 2.5], ["Met", "Not met", "Indeter-\nminate"])
        ax.set_yticks([0.5, 1.5], ["Met", "Not met"] if k == 0 else ["", ""]); ax.tick_params(length=0)
        ax.spines[:].set_visible(False); ax.set_title(name, fontsize=7, fontweight="bold"); ax.set_xlabel("AI outlines")
        if k == 0:
            ax.set_ylabel("Expert outlines")
    lh = [Rectangle((0, 0), 1, 1, fc=c_, ec="none") for c_ in (LIGHT, C["excl"], C["incl"])]  # matrix legend
    fig.legend(lh, ["Same result", "Negative only on AI outlines", "Positive only on AI outlines"], loc="upper right",
               bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=6.5)  # one legend for panels a-c
    # b: discordant volume scatter
    b = axes_in(fig, 0.9, 0.42, 2.2, 1.6)  # wider now that the filter panel is gone
    x, y = disc["expert_discordant_ml_m10"].clip(lower=0.01), disc["harm_discordant_ml_m10"].clip(lower=0.01)
    fl = np.array([exp[p]["FDG_screen"] != ai[p]["FDG_screen"] and ai[p]["FDG_screen"] != "indeterminate" for p in disc.index])
    b.axhline(1, color=GREY, lw=0.6, ls="--", zorder=0); b.axvline(1, color=GREY, lw=0.6, ls="--", zorder=0)  # 1 mL cut-off
    b.scatter(x[~fl], y[~fl], s=4, color="#b3b3b3", lw=0, label="Same result")
    exc = fl & (x < 1).values; b.scatter(x[exc], y[exc], s=8, color=C["excl"], lw=0, label="Negative only on AI")
    inc = fl & (x >= 1).values; b.scatter(x[inc], y[inc], s=9, color=C["incl"], lw=0, marker="^", label="Positive only on AI")
    b.set_xscale("log"); b.set_yscale("log"); clean_ticks(b)
    tk = [0.01, 0.1, 1, 10, 100]
    b.xaxis.set_major_locator(FixedLocator(tk)); b.yaxis.set_major_locator(FixedLocator(tk))
    b.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: "≤0.01" if v <= 0.01 else logfmt(v)))  # zeros clipped to 0.01
    b.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: "≤0.01" if v <= 0.01 else logfmt(v)))
    b.set_xlim(0.007, 700); b.set_ylim(0.007, 700)
    b.set_xlabel("Expert FDG+/PSMA− volume (mL)"); b.set_ylabel("AI FDG+/PSMA− volume (mL)")
    b.text(0.98, 0.02, "FDG screen", transform=b.transAxes, ha="right", va="bottom", fontsize=6.3, color=DARK)
    # c: ablation of extra regions
    c = plt.figure().add_axes([0.1, 0.1, 0.8, 0.8])  # idealised-filter panel now reported in Supplementary Table S1 only (discarded)
    n = pd.read_csv("docs/noextra_ablation.csv"); n = n[(n.margin_mm == 10) & (n.cut_ml == 1.0)].set_index(["rule", "source"])
    rows = [("VISION", "harm"), ("VISION", "harm_nx"), ("FDG_screen", "harm"), ("FDG_screen", "harm_nx")]
    ex = [n.loc[r, "flips_to_ineligible"] for r in rows]; inn = [n.loc[r, "flips_to_eligible"] for r in rows]
    xs = np.array([0, 1, 2.4, 3.4])
    c.bar(xs - 0.18, ex, 0.34, color=C["excl"], label="Negative only on AI"); c.bar(xs + 0.18, inn, 0.34, color=C["incl"], label="Positive only on AI")
    for xx, u, v in zip(xs, ex, inn):
        c.text(xx - 0.18, u + 0.3, u, ha="center", fontsize=6); c.text(xx + 0.18, v + 0.3, v, ha="center", fontsize=6)
    c.set_xticks(xs, ["Model", "False positives\nremoved", "Model", "False positives\nremoved"], fontsize=6.2)
    for xc, t in [(0.5, "VISION"), (2.9, "FDG screen")]:
        c.text(xc, -0.2, t, transform=c.get_xaxis_transform(), ha="center", va="top", fontsize=6.6, fontweight="bold")  # group label
    c.set_ylabel("Patients (n)"); c.set_ylim(0, 21); c.set_xlim(-0.5, 3.9)
    # d: Case C images
    tw, th = 1.08, 1.95
    e_im, a_im = mip_pair("train_0033", "expert")["FDG"], mip_pair("train_0033", "harm")["FDG"]
    bx = fit_box([e_im[0], a_im[0]], tw, th)
    ds = []
    for j, ((img, org), t) in enumerate([(e_im, "Expert"), (a_im, "AI")]):
        ax = axes_in(fig, 3.75 + j * (tw + 0.03), 0.1, tw, th); x0, y0 = tile(ax, img, bx); ds.append(ax)
        lab_in(ax, "FDG", fs=6.3); lab_in(ax, t, "bl", fs=6.3)
        v = disc.loc["train_0033", "expert_discordant_ml_m10" if t == "Expert" else "harm_discordant_ml_m10"]
        lab_in(ax, f"FDG+/PSMA−\n{v:.1f} mL", "br", fs=5.8)
        if t == "AI":  # arrow to the two added FDG foci (F5/F6 at ~(845, 409) px in the source render)
            fx, fy = 845 - org[0] + x0, 409 - org[1] + y0
            ax.annotate("", xy=(fx + 12, fy + 4), xytext=(fx + 75, fy + 55),
                        arrowprops=dict(arrowstyle="-|>", color="white", lw=0.7, mutation_scale=5, shrinkA=0, shrinkB=0))
    lab_in(ds[0], "Case C", "tr", fs=6.3)
    place_letters(fig, [[(mats[0], "a")], [(b, "b"), (ds[0], "c")]])
    credit(fig)  # panel d shows DEEP-PSMA MIPs
    save(fig, "fig5_test1_decisions")


# ==================================================== Fig 6: VLM review ====================================================
def fig4():
    """Fig 6 (review triggers): a patients with a discordant decision released without review per trigger; b operating
    points (patients sent to review vs discordant-decision patients caught) against chance; c per-patient map of the 34
    patients with a discordant decision: which trigger requested review and which rule was discordant.

    Returns:
        None (writes fig6_test2_review.png).
    """
    fh = 4.1
    fig = plt.figure(figsize=(W, fh))
    nW = int(wrong.sum())  # patients with >= 1 discordant decision (34)
    a = axes_in(fig, 1.62, 2.78, 2.0, 1.45)
    rel = [int((~rev[v] & wrong).sum()) for v, _ in TRIG]  # discordant-decision patients with no review requested
    ys = np.arange(len(TRIG))
    a.barh(ys, rel, color=[LIGHT if v == "V0" else DARK for v, _ in TRIG], height=0.6)
    for i, r in enumerate(rel):
        lo, hi = wilson(r, nW); a.plot([lo * nW, hi * nW], [i, i], color=INK, lw=0.6)  # Wilson 95% CI
        a.text(hi * nW + 0.7, i, str(r), va="center", fontsize=6.5)
    a.set_yticks(ys, [nme for _, nme in TRIG]); a.invert_yaxis(); a.set_xlim(0, nW + 4); a.tick_params(axis="y", length=0)
    a.set_xlabel(f"Patients with a discordant output\nnot flagged (n of {nW})")
    b = axes_in(fig, 0.45, 0.38, 3.15, 1.6)
    b.plot([0, 100], [0, nW], color=GREY, lw=0.6, ls="--", zorder=0)  # chance: review a random fraction of patients
    b.set_xlim(-2, 100); b.set_ylim(-1.5, 36)
    p0, p1 = b.transData.transform([(0, 0), (100, nW)])  # chance line in display units, for the label angle
    b.text(86, nW * 0.86 + 1.3, "Chance", fontsize=6.3, color=GREY, ha="center", va="bottom",
           rotation=math.degrees(math.atan2(p1[1] - p0[1], p1[0] - p0[0])), rotation_mode="anchor")
    lab_pos = {"V0": (0.5, 4.2), "V3": (39, 16.5), "M1": (24, 6.2), "M2": (13, 0.9), "M3": (43, 10.5), "V3+M3": (51, 16)}  # label anchors (data)
    lab_ha = {"V3": "right"}
    for v, nme in TRIG:
        nr = int(rev[v].sum()); cau = int((rev[v] & wrong).sum())
        b.scatter(nr, cau, s=14, color=LIGHT if v == "V0" else DARK, ec=INK, lw=0.4, zorder=3)
        lead = dict(arrowstyle="-", lw=0.4, color=GREY, shrinkA=0, shrinkB=2.5) if v in ("M2", "V0") else None  # leader line where crowded
        b.annotate(nme, (nr, cau), xytext=lab_pos[v], textcoords="data", fontsize=6, ha=lab_ha.get(v, "left"), va="center", arrowprops=lead)
    b.set_xlabel("Patients sent to review (n of 100)"); b.set_ylabel("Discordant-output\npatients flagged (n)")
    # c: per-patient matrix
    c = axes_in(fig, 4.55, 0.38, 2.35, 3.45)
    pts = [p for p in ev.patient if wrong[p]]
    trig = TRIG[1:5]  # QC rule and the three MedGemma arms
    order = sorted(pts, key=lambda p: (-sum(rev[v][p] for v, _ in trig), p))  # most-flagged first
    for i, p in enumerate(order):
        for j, (v, _) in enumerate(trig):
            c.add_patch(Rectangle((j + 0.06, i + 0.08), 0.88, 0.84, fc=GREY if rev[v][p] else FAINT, ec="none"))  # mid grey = flagged
        for j, r in enumerate(RULES):
            col, bad = dec_colour(exp[p][r], ai[p][r])
            c.add_patch(Rectangle((len(trig) + 0.5 + j + 0.06, i + 0.08), 0.88, 0.84, fc=col if bad else FAINT, ec="none"))
    c.set_xlim(0, len(trig) + 3.5); c.set_ylim(len(order), 0)
    c.set_xticks([j + 0.5 for j in range(len(trig))] + [len(trig) + 1 + j for j in range(3)],
                 ["QC rule", "M1", "M2", "M3", "TheraP", "VISION", "FDG screen"], rotation=90)
    c.xaxis.tick_top(); c.tick_params(length=0)
    c.set_yticks([0.5, 9.5, 19.5, 29.5, nW - 0.5], ["1", "10", "20", "30", str(nW)])
    c.set_ylabel(f"Patients with ≥ 1 discordant output (n = {nW})")
    c.spines[:].set_visible(False)
    c.text(2, -6.6, "Review requested", ha="center", fontsize=6.6, fontweight="bold")
    c.text(len(trig) + 2, -6.6, "Discordant rule", ha="center", fontsize=6.6, fontweight="bold")
    lh = [Rectangle((0, 0), 1, 1, fc=c_, ec="none") for c_ in (GREY, C["excl"], C["incl"])]
    c.legend(lh, ["Review requested", "Negative only on AI", "Positive only on AI"], loc="upper center", bbox_to_anchor=(0.5, -0.01),
             ncol=2, fontsize=6.2, columnspacing=0.8, handlelength=0.9)
    place_letters(fig, [[(a, "a")], [(c, "c")], [(b, "b")]])
    save(fig, "fig6_test2_review")


# ==================================================== Fig 8: reports ====================================================
def fig5():
    """Fig 8 (report accuracy): a reports with no detected error (Wilson CI); b errors by type; c errors per full report.

    Returns:
        None (writes fig8_test2_reports.png).
    """
    runs = [("pipeline40", "Full report"), ("M1", "Review M1 (images)"), ("M2", "Review M2 (+ measurements)"), ("M3", "Review M3 (+ QC findings)")]
    q = {k: pd.read_csv(f"docs/q2_{k}.csv").fillna(0) for k, _ in runs}
    fig = plt.figure(figsize=(W, 1.95))
    a = axes_in(fig, 1.42, 0.4, 1.35, 1.25)
    b = axes_in(fig, 2.95, 0.4, 1.45, 1.25)
    c = axes_in(fig, 6.05, 0.4, 1.0, 1.25)
    ok = [int((q[k].n_errors == 0).sum()) for k, _ in runs]  # reports with zero detected errors
    for i, v in enumerate(ok):
        lo, hi = wilson(v, 100)
        a.plot([lo * 100, hi * 100], [i, i], color=INK, lw=0.6)  # Wilson 95% CI
        a.scatter(v, i, s=14, color=DARK, zorder=3, lw=0)
        a.text(hi * 100 + 1.5, i, f"{v}", va="center", fontsize=6.5)
    a.set_yticks(range(4), [n for _, n in runs]); a.invert_yaxis(); a.set_xlim(50, 104); a.set_ylim(3.5, -0.5)
    a.set_xlabel("Reports with no detected\nerror (n of 100)"); a.tick_params(axis="y", length=0)
    types = [("wrong_status", "FDG/PSMA status", ACC), ("wrong_site", "Anatomical site", "#333333"),
             ("unsupported_number", "Number not in data", GREY), ("unknown_id", "Unknown lesion ID", LIGHT)]
    left = np.zeros(4)
    for t, lab, col in types:
        v = np.array([q[k][t].sum() if t in q[k] else 0 for k, _ in runs])
        b.barh(range(4), v, left=left, color=col, height=0.6, label=lab, ec="white", lw=0.3); left += v
    b.set_yticks(range(4), [""] * 4); b.invert_yaxis(); b.set_xlabel("Errors detected (n)"); b.set_xlim(0, 40)
    b.tick_params(axis="y", length=0)
    b.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=6.2, labelspacing=0.35, handlelength=0.9, borderaxespad=0)
    cnt = q["pipeline40"].n_errors.astype(int).value_counts().sort_index()
    c.bar(cnt.index, cnt.values, color=DARK, width=0.65)
    for xx, v in zip(cnt.index, cnt.values):
        c.text(xx, v + 1.5, str(v), ha="center", fontsize=6)
    c.set_xlabel("Errors per full report (n)"); c.set_ylabel("Reports (n)"); c.set_xticks(range(0, int(cnt.index.max()) + 1)); c.set_ylim(0, 90)
    place_letters(fig, [[(a, "a"), (b, "b"), (c, "c")]])
    save(fig, "fig8_test2_reports")


# ==================================================== Fig 4: representative cases (good vs poor) ====================================================
CASES = [("A", "train_0045", "Good segmentation,\nconcordant outputs"), ("B", "train_0011", "Failed segmentation,\nconcordant outputs"),
         ("C", "train_0033", "Near-perfect segmentation,\ndiscordant outputs"), ("D", "train_0025", "Missed FDG-only disease,\ndiscordant outputs")]
# Selection (pre-specified criteria, applied to the 100 patients): A = highest FDG Dice among patients with no discordant
# decision and no segmentation failure; B = lowest PSMA Dice with all decisions concordant; C = highest FDG Dice among
# discordant FDG-screen exclusions; D = the patient eligible on AI outlines by all three rules but by none on expert
# outlines. Patients appear by case letter only.


def fig_cases():
    """Fig 4: four cases (columns) x expert / AI outlines (rows), PSMA and FDG MIPs on black at one common pixel scale,
    with Dice, the three decisions and the FDG+/PSMA− volume tabulated underneath.

    Returns:
        None (writes fig4_cases.png).
    """
    fh = 5.55
    fig = plt.figure(figsize=(W, fh)); cv = canvas(fig)
    tw, th = 0.85, 1.9  # tile size (in)
    cg, ig = 0.12, 0.02  # gap between cases and between the two tracers (in)
    cwid = 2 * tw + ig  # case column width
    x0s = [k * (cwid + cg) for k in range(4)]
    mips = {(pid, s): mip_pair(pid, s) for _, pid, _ in CASES for s in ("expert", "harm")}
    bx = fit_box([m[t][0] for m in mips.values() for t in ("PSMA", "FDG")], tw, th)  # one scale for all 16 tiles
    ytop = fh - 0.42  # top of image block
    for k, (lab, pid, title) in enumerate(CASES):
        x = x0s[k]
        cv.text(x, fh - 0.01, f"Case {lab}", fontsize=7.5, fontweight="bold", va="top")
        cv.text(x, fh - 0.15, title.replace("\n", " ") if len(title) < 34 else title, fontsize=6.4, va="top", color=DARK, linespacing=1.1)
        for j, (s, rl) in enumerate([("expert", "Expert"), ("harm", "AI")]):
            for i, t in enumerate(("PSMA", "FDG")):
                ax = axes_in(fig, x + i * (tw + ig), ytop - (j + 1) * th - j * ig, tw, th)
                tile(ax, mips[(pid, s)][t][0], bx)
                lab_in(ax, t, fs=6)  # tracer, top-left
                if i == 0:
                    lab_in(ax, rl, "bl", fs=6)  # outline source, bottom-left of the PSMA tile
        # table below the images
        ty = ytop - 2 * th - ig - 0.1
        cv.text(x, ty, f"Dice: PSMA {disc.loc[pid, 'dice_harm_PSMA']:.2f}, FDG {disc.loc[pid, 'dice_harm_FDG']:.2f}", fontsize=6.6,
                fontweight="bold", va="top")
        cx = [x, x + 0.66, x + 1.2]  # rule / expert / AI columns
        hy = ty - 0.2
        for xx, t in zip(cx, ["Rule", "Expert", "AI"]):
            cv.text(xx, hy, t, fontsize=6.2, va="top", color=GREY)
        cv.plot([x, x + cwid], [hy - 0.14] * 2, color=LIGHT, lw=0.5)  # header rule
        for i, (r, nme) in enumerate(RULES.items()):
            e, a_ = exp[pid][r], ai[pid][r]
            col, bad = dec_colour(e, a_)
            yy = hy - 0.19 - i * 0.16
            cv.text(cx[0], yy, nme, fontsize=6.3, va="top"); cv.text(cx[1], yy, SHORT[e], fontsize=6.3, va="top")
            cv.text(cx[2], yy, SHORT[a_], fontsize=6.3, va="top", color=col, fontweight="bold" if bad else "normal")
        yy = hy - 0.19 - 3 * 0.16
        cv.text(cx[0], yy, "FDG+/PSMA−", fontsize=6.3, va="top")
        cv.text(cx[1], yy, f"{disc.loc[pid, 'expert_discordant_ml_m10']:.1f} mL", fontsize=6.3, va="top")
        cv.text(cx[2], yy, f"{disc.loc[pid, 'harm_discordant_ml_m10']:.1f} mL", fontsize=6.3, va="top")
    credit(fig)  # all tiles are DEEP-PSMA MIPs
    save(fig, "fig4_cases")


MG_CASES = [("E", "train_0013", "Correct flag", "ok"), ("A", "train_0045", "Correct accept", "ok"),
            ("C", "train_0033", "Missed discordance", "excl"), ("F", "train_0002", "False alarm", "incl")]  # first case per M1 outcome class (A, C reused)


def fig_medgemma_cases():
    """Fig 7: representative MedGemma reviews, one case per outcome class under arm M1 (images only). Each row shows
    the fused PET/CT slices the model saw (PSMA and FDG, three coronal depths), the reference standard, the model's
    verbatim QC lines (M1) and its verdicts under arms M1-M3.

    Returns:
        None (writes fig7_medgemma_cases.png).
    """
    rep = {(r["patient"], r["arm"]): r["report"] for r in map(json.loads, open("drive_sync/cases/reports_qcarms_26b.jsonl"))}
    evq = pd.read_csv("docs/eval_qc.csv").set_index("patient")  # reference truth per patient
    verdict = lambda t, tr: (re.search(rf"{tr} QC:\s*(accept|flag)", t, re.I) or [None, "?"])[1].lower()  # parsed accept/flag
    tw, th = 0.66, 1.5  # slice tile (in)
    rh, hdr = 1.8, 0.3  # row pitch and header height (in)
    fh = hdr + 4 * rh
    fig = plt.figure(figsize=(W, fh)); cv = canvas(fig)
    sg, tg = 0.02, 0.1  # gap between slices and between tracers (in)
    xP = 0.0; xF = 3 * tw + 2 * sg + tg  # PSMA and FDG block origins
    xT = xF + 3 * tw + 2 * sg + 0.15  # text column origin
    tcw = W - xT  # text column width (in)
    cv.text(xP + (3 * tw + 2 * sg) / 2, fh - 0.02, "PSMA PET/CT", ha="center", va="top", fontsize=7, fontweight="bold")
    cv.text(xF + (3 * tw + 2 * sg) / 2, fh - 0.02, "FDG PET/CT", ha="center", va="top", fontsize=7, fontweight="bold")
    cv.text(xT, fh - 0.02, "Comparison and MedGemma review", va="top", fontsize=7, fontweight="bold")
    for k, (lab, pid, title, ck) in enumerate(MG_CASES):
        ytop = fh - hdr - k * rh  # top of this row
        sl = {t: fused_slices(pid, t) for t in ("PSMA", "FDG")}
        bx = fit_box(sl["PSMA"] + sl["FDG"], tw, th)  # one scale within the case
        for x0, t in [(xP, "PSMA"), (xF, "FDG")]:
            for i, img in enumerate(sl[t]):
                ax = axes_in(fig, x0 + i * (tw + sg), ytop - th, tw, th); tile(ax, img, bx, "center")
                if k == 0:
                    lab_in(ax, ["35%", "50%", "65%"][i], "br", fs=5.8)  # coronal depth (anteroposterior)
        if k < 3:
            cv.plot([0, W], [ytop - rh + 0.08] * 2, color=LIGHT, lw=0.5)  # thin separator between cases
        # text column
        col = INK if ck == "ok" else ACC  # muted accent marks the two failure classes
        y = ytop - 0.0
        cv.text(xT, y, f"Case {lab}: {title.lower()}", fontsize=7, fontweight="bold", color=col, va="top")
        sf, wd = evq.loc[pid, "seg_failures"], evq.loc[pid, "wrong_decisions"]
        ref_t = (f"Segmentation failure: {sf if isinstance(sf, str) else 'none'}\n"
                 f"Discordant output: {wd.replace('FDG_screen', 'FDG screen') if isinstance(wd, str) else 'none'}")
        cv.text(xT, y - 0.17, ref_t, fontsize=6.2, va="top", color=INK, linespacing=1.15)
        y2 = y - 0.17 - 0.23 - 0.06
        lines = re.findall(r"(?:PSMA|FDG) QC:.*", rep[(pid, "M1")])
        body = "\n".join(textwrap.fill(l.replace(" — ", ": ", 1), 70) for l in lines)
        cv.text(xT, y2, "MedGemma, arm M1 (verbatim):", fontsize=6.2, va="top", color=GREY)
        cv.text(xT, y2 - 0.13, body, fontsize=6.1, va="top", style="italic", color=DARK, linespacing=1.15)
        # verdict table: arms as columns
        vy = ytop - rh + 0.47  # verdict table anchored at the bottom of the row
        vx = [xT, xT + 0.5, xT + 0.98, xT + 1.46]
        for xx, t in zip(vx, ["Verdict", "M1", "M2", "M3"]):
            cv.text(xx, vy, t, fontsize=6.2, va="top", color=GREY)
        for i, tr in enumerate(("PSMA", "FDG")):
            cv.text(vx[0], vy - 0.13 - i * 0.12, tr, fontsize=6.2, va="top")
            for j, arm in enumerate(("M1", "M2", "M3")):
                vd = verdict(rep[(pid, arm)], tr)
                cv.text(vx[j + 1], vy - 0.13 - i * 0.12, vd.capitalize(), fontsize=6.2, va="top", fontweight="bold" if vd == "flag" else "normal")
    credit(fig)  # fused slices from DEEP-PSMA
    save(fig, "fig7_medgemma_cases")


# ==================================================== tables for the manuscript ====================================================
def tables():
    """Numbers for the manuscript tables (cohort, Test 1 segmentation, Test 1 decisions, Test 2 reports)."""
    T = {}
    med = lambda s: f"{s.median():.1f} ({s.quantile(.25):.1f}–{s.quantile(.75):.1f})"
    T["cohort"] = [["Patients", "100"],
                   ["PSMA total tumour volume, mL", med(disc.expert_psma_ttb_ml)], ["FDG total tumour volume, mL", med(disc.expert_fdg_ttb_ml)],
                   ["PSMA lesions per patient", med(scan[scan.tracer == "PSMA"].gt_lesions)], ["FDG lesions per patient", med(scan[scan.tracer == "FDG"].gt_lesions)],
                   ["PSMA SUVmax", med(disc.expert_psma_suvmax)], ["Liver SUVmean (PSMA)", med(disc.psma_liver_suvmean)],
                   ["FDG+/PSMA− volume (10 mm margin), mL", med(disc.expert_discordant_ml_m10)],
                   ["Patients with FDG+/PSMA− ≥ 1 mL", str(int((disc.expert_discordant_ml_m10 >= 1).sum()))],
                   *[[f"Eligible by {n} (expert outlines)", str(sum(exp[p][r] == "eligible" for p in exp))] for r, n in RULES.items()],
                   ["FDG-to-PSMA organ Dice (registration)", med(disc.organ_dice)]]
    e = les[les.source == "expert_vs_harm"]; x = les[les.source == "harm"]
    T["seg"] = []
    for tr in ["PSMA", "FDG"]:
        ee, xx = e[e.tracer == tr], x[x.tracer == tr]
        det = (ee.status == "matched").mean(); fdr = (xx.status == "extra").mean()
        T["seg"].append([tr, f"{disc[f'dice_raw_{tr}'].median():.2f} ({disc[f'dice_raw_{tr}'].mean():.2f})",
                         f"{disc[f'dice_harm_{tr}'].median():.2f} ({disc[f'dice_harm_{tr}'].mean():.2f})",  # median (mean)
                         f"{(ee.status == 'matched').sum():,} / {len(ee):,} ({det:.0%})", f"{(xx.status == 'extra').sum()} ({fdr:.0%})",
                         f"{disc[[f'expert_{tr.lower()}_ttb_ml', f'harm_{tr.lower()}_ttb_ml']].corr('spearman').iloc[0, 1]:.2f}"])
    T["dec"] = []
    kap = {"TheraP": "0.52 (0.31–0.70)", "VISION": "0.69 (0.52–0.82)", "FDG_screen": "0.49 (0.31–0.66)"}  # docs/ci_table.md (harmonised)
    for r, n in RULES.items():
        agree = sum(exp[p][r] == ai[p][r] for p in exp); ind = sum(ai[p][r] == "indeterminate" for p in exp)
        ex = sum(exp[p][r] == "eligible" and ai[p][r] == "ineligible" for p in exp); inc = sum(exp[p][r] == "ineligible" and ai[p][r] == "eligible" for p in exp)
        T["dec"].append([n, str(agree), kap[r], str(ex), str(inc), str(ind)])
    json.dump(T, open("docs/paper_tables.json", "w"), indent=1, ensure_ascii=False)
    return T


if __name__ == "__main__":
    graphical_abstract(); fig_pipeline(); fig_cases(); fig1(); fig2("main"); fig2("supp"); fig3(); fig4(); fig_medgemma_cases(); fig5()
    print(json.dumps(tables(), indent=1, ensure_ascii=False))
