"""
Regenerate every figure for the slides and the report from the committed metrics_*.txt files.

  python make_figures.py            # writes figures/slides/*.png and figures/report/*.png

Deterministic: no randomness, numbers are parsed from the metrics files in this directory.
The few values that exist only in SLURM logs (not in git) are in LOG_ONLY below, each with its
source, so every plotted number is traceable.

Slides: 16:9 (13.33 x 7.5 in), large fonts, title + subtitle baked in.
Report: 6.75 in wide (ACL two-column figure* width), no title (use the LaTeX caption).
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"

# ---------------------------------------------------------------- palette (validated)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RAMP = ["#84b9f3", "#519ced", "#257de0", "#1b64be"]  # ordinal blue, light -> dark (steps 250..550)
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]  # heatmap
MUTED = "#c2c2c2"
INK, INK2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"

# ---------------------------------------------------------------- values only in SLURM logs
LOG_ONLY = {
    # EXPERIMENTS.md Section 4, job 27798715 (full val, pooled 128-slot prefix): no metrics file in git.
    "pooled_val": {"EM": 0.038, "ANLS": 0.076, "loss": 2.446},
    # EXPERIMENTS.md Sections 4, 5.2, 7.3, 7.4: wall-clock training hours on 2x L40S.
    "train_hours": {"pooled": 26.5, "fullvis": 27.5, "planb": 7.9 + 17.8, "planb_long": 7.9 + 15.9 + 18.0},
    # EXPERIMENTS.md Section 7: stage-1 update counts (2-epoch run: 2,061; long run: 4,121 over 4 epochs).
    "stage1_updates": {"planb": (2061, 2), "planb_long": (4121, 4)},
}


# ---------------------------------------------------------------- parsing
def parse_ablation(name: str):
    rows, top = {}, {}
    for line in (HERE / name).read_text(encoding="utf-8").splitlines():
        m = re.match(r"top-10 predictions \[(\w+)\]: (.*)$", line)
        if m:
            top[m.group(1)] = ast.literal_eval(m.group(2))
            continue
        parts = line.split()
        if len(parts) == 7 and parts[0] != "ablation":
            rows[parts[0]] = {
                "n": int(parts[1]), "EM": float(parts[2]), "contains": float(parts[3]),
                "ANLS": float(parts[4]), "loss": float(parts[5]),
                "d_loss": None if parts[6] == "-" else float(parts[6]),
            }
    return rows, top


def parse_compare(name: str):
    rows = {}
    for line in (HERE / name).read_text(encoding="utf-8").splitlines():
        p = line.split()
        if len(p) == 8 and p[0] != "variant":
            rows[p[0]] = dict(zip(["train_loss", "val_loss", "swap_loss", "d_swap", "EM", "ANLS", "swap_ANLS"], map(float, p[1:])))
    return rows


def parse_curve(name: str):
    pts = []
    for line in (HERE / name).read_text(encoding="utf-8").splitlines()[1:]:
        p = line.split()
        if len(p) != 4:
            continue
        ck, loss, swap, d = p[0], float(p[1]), float(p[2]), float(p[3])
        run = "planb_long" if "planb_long" in ck else "planb"
        updates, epochs = LOG_ONLY["stage1_updates"][run]
        m = re.search(r"checkpoint-(\d+)", ck)
        step = int(m.group(1)) if m else updates
        epoch = (2 if run == "planb_long" else 0) + step / (updates / epochs)
        pts.append({"run": run, "epoch": epoch, "loss": loss, "swap": swap, "d": d})
    # The long run's checkpoint-4000 (epoch 5.88) sits on top of its final checkpoint (epoch 6.0) with
    # near-identical values (d 0.173 vs 0.174); keep only the final one so the plot shows one endpoint.
    return [p for i, p in enumerate(pts) if not (i + 1 < len(pts) and pts[i + 1]["epoch"] - p["epoch"] < 0.2)]


STAGE_KEYS = ["pooled", "fullvis", "planb", "planb_long"]
STAGE_LABELS = ["Compressed\nimage", "Full\nimage", "+ OCR\npretraining", "+ Longer OCR\npretraining"]
VAL = {
    "pooled": LOG_ONLY["pooled_val"],
    "fullvis": parse_ablation("metrics_fullvis_val_27801205.txt")[0]["none"],
    "planb": parse_ablation("metrics_planb_val_27826833.txt")[0]["none"],
    "planb_long": parse_ablation("metrics_planb_val_27904876.txt")[0]["none"],
}
ABL = {
    "pooled": parse_ablation("metrics.txt"),
    "fullvis": parse_ablation("metrics_fullvis_ablation_27801205.txt"),
    "planb": parse_ablation("metrics_planb_ablation_27826833.txt"),
    "planb_long": parse_ablation("metrics_planb_ablation_27904876.txt"),
}
OVERFIT = {
    "random": parse_ablation("metrics_overfit_27799140.txt")[0],
    "ambiguous": parse_ablation("metrics_overfit_27801205.txt")[0],
}
CMP5K = parse_compare("metrics_compare_27810962.txt")
CMP20K = {**parse_compare("metrics_compare_27822127.txt"), **parse_compare("metrics_compare_27822128.txt")}
CURVE = parse_curve("metrics_planb_stage1_curve_27892639.txt")


# ---------------------------------------------------------------- layout helpers
@dataclass
class Mode:
    name: str
    size: tuple
    fs: float
    top: float
    titles: bool

    @property
    def k(self) -> float:  # mark-size scale relative to the slide canvas
        return self.fs / 17


SLIDES = Mode("slides", (13.333, 7.5), 17, 0.80, True)
REPORT = Mode("report", (6.75, 3.5), 9, 0.95, False)


def setup(m: Mode):
    plt.rcParams.update({
        "font.family": "Segoe UI", "font.size": m.fs, "text.color": INK,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.labelsize": m.fs * 0.9,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": m.fs * 0.85, "ytick.labelsize": m.fs * 0.85,
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.grid": False,
        "legend.frameon": False, "legend.fontsize": m.fs * 0.85, "pdf.fonttype": 42,
    })


def new_fig(m: Mode, *, left=0.09, right=0.97, bottom=0.14, ncols=1, wspace=0.3, top=None):
    fig = plt.figure(figsize=m.size)
    axes = fig.subplots(1, ncols) if ncols > 1 else [fig.add_subplot(1, 1, 1)]
    fig.subplots_adjust(left=left, right=right, bottom=bottom, top=top or m.top, wspace=wspace)
    for ax in axes:
        style(ax)
    return fig, axes


def style(ax, grid="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_visible(grid != "y")
    ax.spines["bottom"].set_visible(grid != "x")
    if grid:
        ax.grid(axis=grid, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)


def label(ax, x, y, text, m, *, dy=0.0, dx=0.0, ha="center", va="bottom", size=0.85, bold=False, color=INK):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, va=va,
                fontsize=m.fs * size, color=color, fontweight="semibold" if bold else "normal")


FIGS = []


def figure(fn):
    FIGS.append(fn)
    return fn


# ---------------------------------------------------------------- figures
@figure
def f01_training_progress(m):
    """ANLS on the full val set across the four training stages."""
    fig, (ax,) = new_fig(m)
    ys = [VAL[k]["ANLS"] for k in STAGE_KEYS]
    ax.bar(range(4), ys, width=0.5, color=RAMP)
    for i, y in enumerate(ys):
        label(ax, i, y, f"{y:.3f}", m, dy=4, bold=(i == 3), size=0.95)
    ax.set_xticks(range(4), STAGE_LABELS)
    ax.set_ylim(0, 0.14)
    ax.set_ylabel("ANLS (higher is better)")
    return fig, "Each change improved accuracy", "DocVQA validation set (5,349 questions), best model ANLS 0.118"


@figure
def f02_page_ablation(m):
    """Final model: right page vs wrong page vs no page vs no text fusion."""
    fig, (ax,) = new_fig(m)
    r = ABL["planb_long"][0]
    conds = [("Correct\npage", "none"), ("Wrong\npage", "swap_image"), ("No page\n(no visual prefix)", "no_visual"), ("No question\nfusion", "no_text")]
    ys = [r[k]["ANLS"] for _, k in conds]
    ax.bar(range(4), ys, width=0.5, color=[BLUE, MUTED, MUTED, MUTED])
    for i, y in enumerate(ys):
        label(ax, i, y, f"{y:.3f}", m, dy=4, bold=(i == 0), size=0.95)
    ax.set_xticks(range(4), [c for c, _ in conds])
    ax.set_ylim(0, 0.15)
    ax.set_ylabel("ANLS")
    ratio = ys[0] / ys[1]
    ax.annotate(f"{ratio:.1f}x more accurate\nwith the right page", xy=(1, ys[1] + 0.012), xytext=(1.55, 0.115),
                fontsize=m.fs * 0.85, color=INK2, ha="left", arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    return fig, "The model uses the page it is shown", "Final model, first 500 validation questions"


@figure
def f03_image_reliance_growth(m):
    """Delta loss when the image is swapped, per stage."""
    fig, (ax,) = new_fig(m)
    ys = [ABL[k][0]["swap_image"]["d_loss"] for k in STAGE_KEYS]
    ax.plot(range(4), ys, color=BLUE, lw=2.5 * m.k, marker="o", ms=10 * m.k, mec="white", mew=2 * m.k, solid_capstyle="round")
    for i, y in enumerate(ys):
        label(ax, i, y, f"+{y:.2f}", m, dy=12, bold=(i == 3), size=0.95)
    ax.set_xticks(range(4), STAGE_LABELS)
    ax.set_xlim(-0.4, 3.4)
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("Loss increase with a wrong page\n(nats per answer token)")
    return fig, "Reliance on the image more than tripled", "How much worse the answer loss gets when DeepSeek-OCR2 sees another page (500 val questions)"


@figure
def f04_swap_vs_remove(m):
    """Crossover: swapping vs removing the visual prefix, per stage."""
    fig, (ax,) = new_fig(m, right=0.84)
    swap = [ABL[k][0]["swap_image"]["d_loss"] for k in STAGE_KEYS]
    rem = [ABL[k][0]["no_visual"]["d_loss"] for k in STAGE_KEYS]
    for ys, c, name in ((rem, ORANGE, "No page"), (swap, BLUE, "Wrong page")):
        ax.plot(range(4), ys, color=c, lw=2.5 * m.k, marker="o", ms=10 * m.k, mec="white", mew=2 * m.k, label=name)
        label(ax, 3, ys[-1], f"{name}  +{ys[-1]:.2f}", m, dx=14, ha="left", va="center", size=0.9)
    ax.set_xticks(range(4), STAGE_LABELS)
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(0, 1.35)
    ax.set_ylabel("Loss increase vs correct page")
    ax.legend(loc="upper left")
    ax.annotate("after OCR pretraining, no page hurts\nmore than a wrong page", xy=(0.9, 0.85), fontsize=m.fs * 0.8, color=INK2, ha="center")
    return fig, "A wrong page still helps: it carries the gist", "Loss increase when the page is swapped vs removed (500 val questions)"


@figure
def f05_overfit_trap(m):
    """Overfit sanity check: random vs ambiguous subsets."""
    fig, (ax,) = new_fig(m)
    groups = [("Random 256 questions", "random"), ("Ambiguous 256 questions\n(same question, 16 different pages)", "ambiguous")]
    w = 0.3
    for j, (abl, c, name) in enumerate((("none", BLUE, "Correct page"), ("swap_image", ORANGE, "Wrong page"))):
        xs = [i + (j - 0.5) * (w + 0.02) for i in range(2)]
        ys = [OVERFIT[g][abl]["EM"] * 100 for _, g in groups]
        ax.bar(xs, ys, width=w, color=c, label=name)
        for x, y in zip(xs, ys):
            label(ax, x, y, f"{y:.0f}%", m, dy=4, size=0.95)
    ax.set_xticks(range(2), [g for g, _ in groups])
    ax.set_ylim(0, 110)
    ax.set_ylabel("Exact match on the training set (%)")
    ax.legend(loc="upper right")
    return fig, "Unique questions can be memorized without the image", "Overfit test, full visual prefix: only the ambiguous set forces the model to read the page"


@figure
def f06_data_hunger(m):
    """Image reliance vs amount of training data (same config)."""
    fig, (ax,) = new_fig(m, bottom=0.16)
    pts = [(5_000, CMP5K["base"]["d_swap"], "5k questions\n1 epoch"),
           (20_000, CMP20K["base"]["d_swap"], "20k questions\n1 epoch"),
           (39_463 * 3, ABL["fullvis"][0]["swap_image"]["d_loss"], "39k questions\n3 epochs")]
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    ax.plot(xs, ys, color=BLUE, lw=2.5 * m.k, marker="o", ms=10 * m.k, mec="white", mew=2 * m.k)
    for x, y, t in pts:
        label(ax, x, y, f"+{y:.2f}", m, dy=12, size=0.95, bold=True)
        label(ax, x, 0, t, m, dy=-10, va="top", size=0.8, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(3_000, 220_000)
    ax.set_ylim(0, 0.4)
    ax.set_xticks([])
    ax.minorticks_off()
    ax.set_xlabel("Training questions seen (log scale)", labelpad=m.fs * 3)
    ax.set_ylabel("Loss increase with a wrong page")
    return fig, "Using the image takes a lot of data", "Full visual prefix, same config; image reliance on 500 val questions"


@figure
def f07_ocr_pretraining_curve(m):
    """Stage-1 OCR pretraining: loss and image reliance vs epochs (small multiples, no dual axis)."""
    fig, (a1, a2) = new_fig(m, ncols=2, wspace=0.28, bottom=0.15)
    for ax, key, ylab, ylim in ((a1, "loss", "Transcription loss, correct page", (1.5, 2.0)),
                                (a2, "d", "Loss increase with a wrong page", (0, 0.2))):
        for run, c in (("planb", MUTED), ("planb_long", BLUE)):
            p = [q for q in CURVE if q["run"] == run]
            ax.plot([q["epoch"] for q in p], [q[key] for q in p], color=c, lw=2.5 * m.k, marker="o", ms=9 * m.k, mec="white", mew=2 * m.k,
                    label={"planb": "first run (2 epochs)", "planb_long": "continued run (+4 epochs)"}[run])
        ax.set_xlabel("OCR pretraining epochs")
        ax.set_ylabel(ylab)
        ax.set_ylim(*ylim)
        ax.set_xlim(0.5, 6.4)
    last = CURVE[-1]
    label(a2, last["epoch"], last["d"], f"+{last['d']:.2f}", m, dy=10, bold=True)
    dip = [q for q in CURVE if q["run"] == "planb_long"][0]
    a2.annotate("learning-rate\nrestart", xy=(dip["epoch"], dip["d"]), xytext=(dip["epoch"] + 0.4, 0.035),
                fontsize=m.fs * 0.75, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    a1.legend(loc="upper right")
    return fig, "Reading practice helps, then levels off", "Stage-1 OCR pretraining, 300 validation transcription chunks"


@figure
def f08_variants(m):
    """Projector variants at 5k questions: all within noise."""
    fig, (ax,) = new_fig(m, left=0.2)
    names = {"base": "Base", "keyv": "Keys from V", "prefill": "Prefill with image", "keyv_prefill": "Both"}
    order = ["base", "keyv", "prefill", "keyv_prefill"]
    ys = range(len(order))[::-1]
    for y, k in zip(ys, order):
        r = CMP5K[k]
        ax.plot([r["swap_ANLS"], r["ANLS"]], [y, y], color=MUTED, lw=2, zorder=1)
        ax.scatter([r["ANLS"]], [y], s=130 * m.k ** 2, color=BLUE, edgecolor="white", linewidth=2 * m.k, zorder=3, label="Correct page" if k == "base" else None)
        ax.scatter([r["swap_ANLS"]], [y], s=130 * m.k ** 2, color=ORANGE, edgecolor="white", linewidth=2 * m.k, zorder=3, label="Wrong page" if k == "base" else None)
        right = r["ANLS"] >= r["swap_ANLS"]  # label sits beside the blue (correct-page) dot, outside the pair
        label(ax, r["ANLS"], y, f"{r['ANLS']:.3f}", m, dx=12 if right else -12, ha="left" if right else "right", va="center", size=0.85)
    style(ax, grid="x")
    ax.set_yticks(list(ys), [names[k] for k in order])
    ax.set_xlim(0.03, 0.055)
    ax.set_ylim(-0.6, 3.9)
    ax.set_xlabel("ANLS")
    ax.legend(loc="upper right", ncols=2)
    return fig, "Projector design tweaks are within noise", "4 variants, 5k training questions x 1 epoch, 500 val questions"


@figure
def f09_components(m):
    """Final model: what removing each part costs (loss)."""
    fig, (ax,) = new_fig(m, left=0.27)
    r = ABL["planb_long"][0]
    items = [("Wrong page", r["swap_image"]["d_loss"], MUTED), ("Remove visual prefix", r["no_visual"]["d_loss"], BLUE),
             ("Remove question fusion", r["no_text"]["d_loss"], BLUE)]
    ys = range(len(items))[::-1]
    for y, (name, v, c) in zip(ys, items):
        ax.barh(y, v, height=0.5, color=c)
        label(ax, v, y, f"+{v:.2f}", m, dx=8, ha="left", va="center", size=0.95, bold=True)
    style(ax, grid="x")
    ax.set_yticks(list(ys), [i[0] for i in items])
    ax.set_xlim(0, 2.8)
    ax.set_xlabel(f"Loss increase over the full model ({r['none']['loss']:.2f} nats/token)")
    return fig, "Both projectors matter", "Final model, 500 validation questions: removing either part costs more than a wrong page"


def _is_number(s: str) -> bool:
    return bool(re.fullmatch(r"[\d.,%:/$\-]+", s))


@figure
def f10_favourite_guesses(m):
    """Most frequent predictions, correct vs wrong page (final model)."""
    fig, axes = new_fig(m, ncols=2, left=0.22, wspace=0.75, bottom=0.12)
    top = ABL["planb_long"][1]
    for ax, key, sub in ((axes[0], "none", "Correct page"), (axes[1], "swap_image", "Wrong page")):
        rows = top[key][:8]
        ys = range(len(rows))[::-1]
        for y, (txt, n) in zip(ys, rows):
            ax.barh(y, n, height=0.55, color=BLUE if _is_number(txt) else ORANGE)
            label(ax, n, y, str(n), m, dx=6, ha="left", va="center", size=0.8)
        style(ax, grid="x")
        ax.set_yticks(list(ys), [f"“{t}”" for t, _ in rows], fontsize=m.fs * 0.8)
        ax.set_xlim(0, 25)
        ax.set_title(sub, fontsize=m.fs * 0.95, color=INK, loc="left", fontweight="semibold")
        ax.set_xlabel("times predicted (of 500)")
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color=BLUE, label="number"), Patch(color=ORANGE, label="name")], loc="lower right")
    return fig, "When unsure, it guesses typical DocVQA answers", "Most frequent predictions of the final model on 500 validation questions"


@figure
def f11_ablation_heatmap(m):
    """All stages x all conditions, ANLS (sequential ramp)."""
    fig, (ax,) = new_fig(m, left=0.2, bottom=0.04)
    conds = [("Correct page", "none"), ("Wrong page", "swap_image"), ("No page", "no_visual"), ("No question fusion", "no_text")]
    vals = [[ABL[k][0][c]["ANLS"] for _, c in conds] for k in STAGE_KEYS]
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("seq_blue", SEQ)  # one hue, light -> dark
    vmax = 0.13
    for i, row in enumerate(vals):
        for j, v in enumerate(row):
            ax.add_patch(plt.Rectangle((j + 0.02, len(vals) - 1 - i + 0.02), 0.96, 0.96, color=cmap(min(v / vmax, 1))))
            ax.text(j + 0.5, len(vals) - 1 - i + 0.5, f"{v:.3f}", ha="center", va="center",
                    fontsize=m.fs * 0.9, color="white" if v / vmax > 0.5 else INK)
    ax.set_xlim(0, 4)
    ax.set_ylim(0, 4)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.grid(False)
    ax.set_xticks([j + 0.5 for j in range(4)], [c for c, _ in conds])
    ax.set_yticks([3.5 - i for i in range(4)], [s.replace("\n", " ") for s in STAGE_LABELS])
    ax.xaxis.tick_top()
    return fig, "Every stage, every condition", "ANLS on 500 validation questions; darker = higher"


@figure
def f12_compute(m):
    """Training wall-clock hours vs ANLS."""
    fig, (ax,) = new_fig(m, bottom=0.15)
    hrs = LOG_ONLY["train_hours"]
    xs, ys = [hrs[k] for k in STAGE_KEYS], [VAL[k]["ANLS"] for k in STAGE_KEYS]
    ax.plot(xs, ys, color=MUTED, lw=1.5, zorder=1)
    ax.scatter(xs, ys, s=[140 * m.k ** 2] * 3 + [200 * m.k ** 2], c=RAMP, edgecolor="white", linewidth=2 * m.k, zorder=3)
    offsets = [(-10, 8, "right"), (10, -18, "left"), (-10, 8, "right"), (-12, 8, "right")]
    for (x, y), lab, (dx, dy, ha) in zip(zip(xs, ys), STAGE_LABELS, offsets):
        label(ax, x, y, lab.replace("\n", " ") + f"  ({y:.3f})", m, dx=dx, dy=dy, ha=ha, size=0.8)
    style(ax, grid="both")
    ax.set_xlim(20, 45)
    ax.set_ylim(0.06, 0.13)
    ax.set_xlabel("Training time (hours on 2x L40S, all stages)")
    ax.set_ylabel("Validation ANLS")
    return fig, "OCR pretraining gained accuracy at the same cost", "Longer pretraining added another +0.016 ANLS for ~16 more hours (each point = one full pipeline, 5,349 val questions)"


@figure
def f13_scorecard(m):
    """Headline numbers as stat tiles."""
    fig = plt.figure(figsize=m.size)
    r = ABL["planb_long"][0]
    tiles = [
        (f"{VAL['planb_long']['ANLS']:.3f}", "ANLS, best model\n(5,349 val questions)"),
        (f"{r['none']['ANLS'] / r['swap_image']['ANLS']:.1f}x", "more accurate with the\nright page than a wrong one"),
        (f"{OVERFIT['ambiguous']['none']['EM']:.0%} → {OVERFIT['ambiguous']['swap_image']['EM']:.0%}", "overfit set: exact match,\nright page → wrong page"),
        (f"+{r['swap_image']['d_loss']:.2f}", "loss increase with a wrong page\n(was +0.17 at the start)"),
    ]
    top = m.top if m.titles else 0.95
    w, gap = 0.215, 0.02
    x0 = (1 - 4 * w - 3 * gap) / 2
    for i, (big, small) in enumerate(tiles):
        x = x0 + i * (w + gap)
        fig.patches.append(FancyBboxPatch((x, 0.22), w, top - 0.36, boxstyle="round,pad=0,rounding_size=0.015",
                                          transform=fig.transFigure, facecolor="#f9f9f9", edgecolor=GRID, lw=1))
        fig.text(x + w / 2, 0.22 + (top - 0.36) * 0.63, big, ha="center", va="center", fontsize=m.fs * (2.4 if m.titles else 1.9),
                 fontweight="semibold", color=BLUE if i == 0 else INK)
        fig.text(x + w / 2, 0.22 + (top - 0.36) * 0.24, small, ha="center", va="center", fontsize=m.fs * 0.8, color=INK2)
    return fig, "Results at a glance", "DeepSeek-OCR2 → Qwen2.5-14B KV-cache transfer on DocVQA"


@figure
def f14_pipeline(m):
    """Method diagram: trained parts in blue, frozen models in gray."""
    fig = plt.figure(figsize=m.size)
    ax = fig.add_axes([0.02, 0.04, 0.96, (m.top if m.titles else 0.95) - 0.06])
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 8)
    ax.axis("off")
    fs = m.fs * 0.8

    def box(x, y, w, h, text, kind):
        fc, ec, tc = {"frozen": ("#efefef", AXIS, INK), "trained": ("#cce3fd", BLUE, INK), "data": ("white", AXIS, INK2),
                      "cache": ("white", BLUE, INK)}[kind]
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18", fc=fc, ec=ec, lw=1.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc,
                fontweight="semibold" if kind in ("frozen", "trained") else "normal")

    def arrow(x1, y1, x2, y2, text=None, tx=0, ty=0.18):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4 * m.k, mutation_scale=16 * m.k))
        if text:
            ax.text((x1 + x2) / 2 + tx, (y1 + y2) / 2 + ty, text, ha="center", va="bottom", fontsize=fs * 0.85, color=INK2)

    box(0.2, 5.6, 2.4, 1.3, "Document\nimage", "data")
    box(0.2, 1.6, 2.4, 1.3, "Question", "data")
    box(3.6, 4.9, 2.8, 2.7, "DeepSeek-OCR2\n(3B, frozen)\nsees image\n+ question", "frozen")
    box(7.5, 5.7, 2.8, 1.5, "Visual\nprojector", "trained")
    box(7.5, 2.2, 2.8, 1.5, "Text\nprojector", "trained")
    box(11.2, 3.3, 1.9, 2.8, "Cache\n[visual\nprefix ;\nfused\nquestion]", "cache")
    box(13.6, 3.9, 2.2, 1.6, "Qwen2.5-14B\n(frozen)", "frozen")
    arrow(2.6, 6.25, 3.6, 6.25)
    arrow(2.6, 2.25, 3.6, 5.2)
    arrow(6.4, 6.45, 7.5, 6.45, "image KV")
    arrow(6.4, 5.1, 7.5, 3.3)
    ax.text(7.15, 4.35, "question KV", ha="left", va="center", fontsize=fs * 0.85, color=INK2)
    arrow(2.6, 1.95, 7.5, 2.6, "Qwen's own question KV", ty=-0.6)
    arrow(10.3, 6.45, 11.2, 5.6)
    arrow(10.3, 2.95, 11.2, 3.8)
    arrow(13.1, 4.7, 13.6, 4.7)
    arrow(14.7, 3.9, 14.7, 2.4)
    ax.text(14.7, 2.0, "Answer", ha="center", va="center", fontsize=fs, fontweight="semibold")
    ax.add_patch(FancyBboxPatch((0.3, 0.25), 0.5, 0.35, boxstyle="round,pad=0,rounding_size=0.08", fc="#cce3fd", ec=BLUE, lw=1.4))
    ax.text(0.95, 0.42, "trained (only the projectors)", va="center", fontsize=fs * 0.9, color=INK2)
    ax.add_patch(FancyBboxPatch((5.2, 0.25), 0.5, 0.35, boxstyle="round,pad=0,rounding_size=0.08", fc="#efefef", ec=AXIS, lw=1.4))
    ax.text(5.85, 0.42, "frozen", va="center", fontsize=fs * 0.9, color=INK2)
    ax.text(7.6, 0.42, "Qwen never sees the image, only the projected cache", va="center", fontsize=fs * 0.9, color=INK2, style="italic")
    return fig, "How the pipeline works", "The text-only model answers from the vision model's KV cache"


# ---------------------------------------------------------------- render
def render():
    for m in (SLIDES, REPORT):
        setup(m)
        d = OUT / m.name
        d.mkdir(parents=True, exist_ok=True)
        for fn in FIGS:
            fig, title, subtitle = fn(m)
            if m.titles:
                fig.text(0.04, 0.95, title, fontsize=m.fs * 1.45, fontweight="semibold", color=INK, va="top")
                fig.text(0.04, 0.885, subtitle, fontsize=m.fs * 0.9, color=INK2, va="top")
            stem = fn.__name__[1:]
            fig.savefig(d / f"{stem}.png", dpi=150 if m.name == "slides" else 300, facecolor="white")
            plt.close(fig)
            print(f"[figures] {m.name}/{stem}")


if __name__ == "__main__":
    render()
