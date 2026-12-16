"""Figure 1 of the paper: the system and the path of a scale-out, with the parts this work
changes (A-D) and the stages of vLLM's start, stock against shipped caches plus the model on
local NVMe read in the background.

    python3 -m experiments.architecture_figure     # writes paper/figures/architecture.pdf

Stage times come from the cold-start runs (results/coldstart2, through pipeline_stages and
analyze_coldstart), the boot times from results/boot_gpu, and the disk rate from
results/coldstart2/volumes.txt. The only typed numbers are the totals 376 and 78 s, checked
against results/coldstart2/summary.md, and the 74 MB of compile caches.
"""

from __future__ import annotations

import re
import statistics
from pathlib import Path
from typing import Any, TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import (Circle, Ellipse, FancyBboxPatch, Polygon,  # noqa: E402
                                Rectangle)
from matplotlib.text import Text  # noqa: E402

from experiments import analyze_coldstart as cs  # noqa: E402
from experiments.make_paper_figures import OUT, ROOT, pipeline_stages, style  # noqa: E402

REPO = ROOT
W, H = 6.75, 2.70

INK, GREY, LIGHT = "#191919", "#5c5c5c", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"
BLUE_TINT, ORANGE_TINT, PANEL = "#eaf2fc", "#fde8dd", "#f7f7f7"
LW, LW_BOX = 0.7, 0.6
FS, FS_SMALL, FS_TITLE = 6.5, 6.0, 7.0

Point = tuple[float, float]


class Stage(TypedDict):
    name: str
    stock: float
    ours: float


STOCK_TOTAL, OURS_TOTAL, CACHE_MB = 376, 78, 74  # typed; totals checked below


def stage_numbers() -> tuple[list[Stage], str, str]:
    """Stages of vLLM's start as drawn, with float seconds stock and with our steps,
    computed as pipeline_stages() does, and checked against its rounded strings."""
    labels = pipeline_stages()
    runs = [r for r in cs.load() if r.downloaded_s == 0]

    def group(cond: str, idx: list[int]) -> float:
        rs = [r for r in runs if r.condition == cond]
        return statistics.mean(sum(r.stages[i] for i in idx) for r in rs)

    names = ["CPU init", "load weights", "profile run, JIT compile", "CUDA graphs",
             "KV cache, HTTP"]
    idx = [[0, 1, 2], [3], [4], [5], [6]]
    stages: list[Stage] = []
    for k, (name, i) in enumerate(zip(names, idx)):
        s, o = group("stock_cold", i), group("shipped_cold_nvme_prefetch", i)
        assert labels[k + 1]["time"] == f"{s:.0f} → {o:.0f} s", (labels[k + 1], s, o)
        stages.append({"name": name, "stock": s, "ours": o})
    # typed totals against the summary table
    summary = (REPO / "results" / "coldstart2" / "summary.md").read_text()
    for cond, typed in (("stock_cold", STOCK_TOTAL), ("shipped_cold_nvme_prefetch", OURS_TOTAL)):
        m = re.search(rf"\| `{cond}` \|[^|]*\| \d+ \| ([\d.]+) \|", summary)
        assert m and round(float(m.group(1))) == typed, (cond, m and m.group(1))
    assert round(sum(s["stock"] for s in stages)) == STOCK_TOTAL
    assert round(sum(s["ours"] for s in stages)) == OURS_TOTAL
    boot, _, fresh = labels[0]["time"].partition("\n")  # "17 s", "new machine: 49 min"
    return stages, boot, fresh.replace("new machine: ", "")


def ebs_throughput() -> str:
    """Provisioned throughput of the machines' EBS volumes, in MiB/s (last column of
    results/coldstart2/volumes.txt: instance, volume, type, GB, IOPS, MiB/s)."""
    rows = (REPO / "results" / "coldstart2" / "volumes.txt").read_text().split("\n")
    rates = {r.split("\t")[-1] for r in rows if r.strip()}
    assert len(rates) == 1, rates
    return rates.pop()


# --- drawing helpers --------------------------------------------------------------------


def text(ax: Axes, x: float, y: float, s: str, size: float = FS, **kw: Any) -> Text:
    kw.setdefault("ha", "center")
    kw.setdefault("va", "center")
    kw.setdefault("color", INK)
    return ax.text(x, y, s, fontsize=size, linespacing=1.1, **kw)


def width(ax: Axes, s: str, size: float = FS, **kw: Any) -> float:
    """Width of a text in inches."""
    t = ax.text(0, 0, s, fontsize=size, linespacing=1.1, **kw)
    fig = ax.figure
    assert isinstance(fig, Figure)
    w = float(t.get_window_extent().width) / fig.dpi
    t.remove()
    return w


def box(ax: Axes, x: float, y: float, w: float, h: float, title: str, sub: str = "",
        fill: str = "white", edge: str = GREY, lw: float = LW_BOX, r: float = 0.03) -> None:
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                facecolor=fill, edgecolor=edge, linewidth=lw, zorder=3))
    cx, cy = x + w / 2, y + h / 2
    if sub:
        text(ax, cx, cy + 0.055, title, FS_TITLE, fontweight="bold", zorder=4)
        text(ax, cx, cy - 0.065, sub, FS_SMALL, color=GREY, zorder=4)
    else:
        text(ax, cx, cy, title, FS_TITLE, fontweight="bold", zorder=4)


def container(ax: Axes, x: float, y: float, w: float, h: float) -> None:
    ax.add_patch(Rectangle((x, y), w, h, facecolor=PANEL, edgecolor=GREY, linewidth=0.8,
                           zorder=1))


def title(ax: Axes, x: float, y: float, name: str, sub: str) -> float:
    """A machine's name in bold, then a grey note; returns where the note ends."""
    text(ax, x, y, name, FS_TITLE + 0.5, ha="left", fontweight="bold", zorder=2)
    x2 = x + width(ax, name, FS_TITLE + 0.5, fontweight="bold") + 0.05
    text(ax, x2, y, sub, FS_SMALL, ha="left", color=GREY, zorder=2)
    return x2 + width(ax, sub, FS_SMALL)


def cylinder(ax: Axes, x: float, y: float, w: float, h: float, title_: str, sub: str,
             edge: str = GREY) -> None:
    e = 0.06  # height of the end ellipses
    ax.add_patch(Ellipse((x + w / 2, y + e / 2), w, e, facecolor="white", edgecolor=edge,
                         linewidth=LW_BOX, zorder=3))
    ax.add_patch(Rectangle((x, y + e / 2), w, h - e, facecolor="white", edgecolor="none",
                           zorder=3))
    for xx in (x, x + w):
        ax.plot([xx, xx], [y + e / 2, y + h - e / 2], color=edge, lw=LW_BOX, zorder=3,
                solid_capstyle="butt")
    ax.add_patch(Ellipse((x + w / 2, y + h - e / 2), w, e, facecolor="white", edgecolor=edge,
                         linewidth=LW_BOX, zorder=3))
    cx, cy = x + w / 2, y + (h - e) / 2
    text(ax, cx, cy + 0.05, title_, FS_TITLE, fontweight="bold", zorder=4)
    text(ax, cx, cy - 0.065, sub, FS_SMALL, color=GREY, zorder=4)


def chip(ax: Axes, x: float, y: float, w: float, h: float, title_: str, sub: str) -> None:
    """A GPU: a box with pins on its top and bottom edges."""
    ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=GREY, linewidth=LW_BOX,
                           zorder=3))
    n = round(w / 0.1)
    for k in range(n):
        px = x + w * (k + 1) / (n + 1)
        ax.plot([px, px], [y + h, y + h + 0.035], color=GREY, lw=LW_BOX, zorder=3)
        ax.plot([px, px], [y, y - 0.035], color=GREY, lw=LW_BOX, zorder=3)
    text(ax, x + w / 2, y + h / 2 + 0.05, title_, FS_TITLE, fontweight="bold", zorder=4)
    text(ax, x + w / 2, y + h / 2 - 0.065, sub, FS_SMALL, color=GREY, zorder=4)


def document(ax: Axes, x: float, y: float, w: float, h: float, label: str) -> None:
    f = 0.06
    ax.add_patch(Polygon([(x, y), (x + w, y), (x + w, y + h - f), (x + w - f, y + h),
                          (x, y + h)], closed=True, facecolor="white", edgecolor=GREY,
                         linewidth=LW_BOX, zorder=3))
    ax.plot([x + w - f, x + w - f, x + w], [y + h, y + h - f, y + h - f], color=GREY,
            lw=LW_BOX, zorder=3)
    text(ax, x + w / 2 - 0.02, y + h / 2 - 0.015, label, FS_SMALL, zorder=4)


def line(ax: Axes, pts: list[Point], color: str = INK, dashed: bool = False, lw: float = LW,
         z: float = 5) -> None:
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, linestyle=(0, (3.0, 1.6)) if dashed else "-",
            zorder=z, solid_capstyle="butt", dash_capstyle="butt", solid_joinstyle="miter")


def arrow(ax: Axes, pts: list[Point], color: str = INK, dashed: bool = False, lw: float = LW,
          z: float = 5) -> None:
    """A polyline with an arrowhead at its last point."""
    if len(pts) > 2:
        line(ax, pts[:-1], color, dashed, lw, z)
    ax.annotate("", xy=pts[-1], xytext=pts[-2], zorder=z,
                arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw,
                            "linestyle": (0, (3.0, 1.6)) if dashed else "-",
                            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 6})


def step(ax: Axes, x: float, y: float, n: int, r: float = 0.058, size: float = FS) -> None:
    """A numbered control step: a blue disc with a white digit."""
    ax.add_patch(Circle((x, y), r, facecolor=BLUE, edgecolor="none", zorder=6))
    text(ax, x, y - 0.004, str(n), size, color="white", fontweight="bold", zorder=7)


def inline_step(ax: Axes, x: float, y: float, before: str, n: int, color: str = GREY) -> None:
    """Text followed by a small step disc, e.g. 'after (4)'; left-aligned at x."""
    text(ax, x, y, before, FS_SMALL, ha="left", color=color, zorder=4)
    r = 0.05
    step(ax, x + width(ax, before, FS_SMALL) + 0.02 + r, y, n, r=r, size=FS_SMALL)


def tag(ax: Axes, x: float, y: float, letter: str, label: str,
        ha: str = "left") -> tuple[float, float, float, float]:
    """A step of this work: an orange square with its letter, then the label.
    Returns the tag's (left, right, bottom, top)."""
    s = 0.105
    tw = width(ax, label, FS_SMALL)
    nl = label.count("\n") + 1
    th = 0.085 * nl + 0.01 * (nl - 1)
    total = s + 0.045 + tw
    x0 = x if ha == "left" else (x - total if ha == "right" else x - total / 2)
    pad = 0.025
    hh = max(th, s) / 2 + pad
    ax.add_patch(FancyBboxPatch((x0 - pad, y - hh), total + 2 * pad, 2 * hh,
                                boxstyle="round,pad=0,rounding_size=0.03", facecolor=ORANGE_TINT,
                                edgecolor=ORANGE, linewidth=LW_BOX, zorder=6))
    ax.add_patch(Rectangle((x0, y - s / 2), s, s, facecolor=ORANGE, edgecolor="none", zorder=7))
    if letter:
        text(ax, x0 + s / 2, y - 0.003, letter, FS_SMALL, fontweight="bold", zorder=8)
    text(ax, x0 + s + 0.045, y, label, FS_SMALL, ha="left", zorder=8)
    return x0 - pad, x0 + total + pad, y - hh, y + hh


def check(fig: Figure, ax: Axes) -> list[str]:
    """Report texts that overlap each other or leave the figure."""
    boxes = [(t.get_text(), t.get_window_extent()) for t in ax.texts if t.get_text()]
    full = fig.bbox
    problems = []
    for i, (s1, b1) in enumerate(boxes):
        if b1.x0 < full.x0 or b1.x1 > full.x1 or b1.y0 < full.y0 or b1.y1 > full.y1:
            problems.append(f"outside: {s1!r}")
        for s2, b2 in boxes[i + 1:]:
            if b1.overlaps(b2) and len(s1) > 1 and len(s2) > 1:
                problems.append(f"overlap: {s1!r} {s2!r}")
    return problems


# --- the figure -------------------------------------------------------------------------


def draw(out: Path = OUT / "architecture.pdf") -> Path:
    stages, boot, fresh = stage_numbers()
    style()
    plt.rcParams["savefig.bbox"] = "standard"  # keep the page size exact: 6.75 x 2.7 in
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # rows (inches from the bottom)
    top_y0, top_y1 = 2.40, 2.66          # autoscaler
    mach_y0, mach_y1 = 0.60, 2.06        # machine containers
    up_y0, up_y1 = 1.76, 1.98            # gpu0 upper row: endpoints file, replica 0
    mid_y0, mid_y1 = 1.32, 1.62          # request row: load generator, router, vLLM processes
    mid = (mid_y0 + mid_y1) / 2
    disk_y0, disk_y1 = 0.86, 1.15        # disks
    ctrl = (mach_y1 + top_y0) / 2        # height of the step discs

    # machines
    g0x0, g0x1 = 0.05, 2.30
    g1x0, g1x1 = 2.50, W - 0.05
    container(ax, g0x0, mach_y0, g0x1 - g0x0, mach_y1 - mach_y0)
    container(ax, g1x0, mach_y0, g1x1 - g1x0, mach_y1 - mach_y0)
    title(ax, g0x0 + 0.07, mach_y1 - 0.08, "gpu0", "always on")
    title(ax, g1x0 + 0.07, mach_y1 - 0.08, "gpu1", "new replica")
    inline_step(ax, g1x0 + 0.07, mach_y1 - 0.20, "stopped until", 2)

    # gpu0 parts
    file_x = (0.92, 1.38)
    document(ax, file_x[0], up_y0, file_x[1] - file_x[0], up_y1 - up_y0, "endpoints\nfile")
    box(ax, 1.45, up_y0, 0.76, up_y1 - up_y0, "replica 0", "vLLM on one L40S")
    box(ax, 0.14, mid_y0, 0.58, mid_y1 - mid_y0, "load\ngenerator")
    router = (0.92, 1.78)
    box(ax, router[0], mid_y0, router[1] - router[0], mid_y1 - mid_y0, "router",
        "Envoy + llm-d picker")
    disk0 = (0.14, 0.86)
    cylinder(ax, disk0[0], disk_y0, disk0[1] - disk0[0], disk_y1 - disk_y0, "EBS disk",
             "env, caches, model")

    # gpu1 parts
    api, eng, gpu = (2.95, 3.90), (4.25, 5.20), (5.55, 6.40)
    box(ax, api[0], mid_y0, api[1] - api[0], mid_y1 - mid_y0, "API server", "vLLM process 1")
    box(ax, eng[0], mid_y0, eng[1] - eng[0], mid_y1 - mid_y0, "engine core", "vLLM process 2")
    chip(ax, gpu[0], mid_y0 + 0.03, gpu[1] - gpu[0], mid_y1 - mid_y0 - 0.06, "L40S", "GPU")
    cylinder(ax, api[0], disk_y0, api[1] - api[0], disk_y1 - disk_y0, "EBS disk",
             "env, caches, model")
    cylinder(ax, eng[0], disk_y0, eng[1] - eng[0], disk_y1 - disk_y0, "local NVMe",
             "empty after stop")

    # request path
    arrow(ax, [(0.72, mid), (router[0], mid)])
    split = 2.02
    arrow(ax, [(router[1], mid), (split, mid), (split, up_y0)])
    arrow(ax, [(split, mid), (api[0], mid)])
    ax.add_patch(Circle((split, mid), 0.017, facecolor=INK, edgecolor="none", zorder=6))
    inline_step(ax, g1x0 + 0.05, mid - 0.085, "after", 4)
    fx = (file_x[0] + file_x[1]) / 2
    arrow(ax, [(fx, up_y0), (fx, mid_y1)])  # the picker reloads the file
    arrow(ax, [(api[1], mid), (eng[0], mid)])
    arrow(ax, [(eng[1], mid), (gpu[0], mid)])
    # reads from the disks inside gpu1
    for c in (api, eng):
        arrow(ax, [((c[0] + c[1]) / 2, disk_y1), ((c[0] + c[1]) / 2, mid_y0)])
    text(ax, (api[0] + api[1]) / 2 + 0.05, (disk_y1 + mid_y0) / 2, f"{ebs_throughput()} MiB/s",
         FS_SMALL, ha="left", color=GREY)

    # this work: A shipped caches, B NVMe + background read, C text-only, D faster fill
    ship_y = (disk_y0 + disk_y1) / 2 - 0.03
    arrow(ax, [(disk0[1], ship_y), (api[0], ship_y)], color=ORANGE, lw=0.8)
    tag(ax, disk0[1] + 0.12, ship_y + 0.12, "A", f"ship {CACHE_MB} MB of compile caches")
    b = tag(ax, eng[1] + 0.15, (disk_y0 + disk_y1) / 2 - 0.02, "B",
            "model on local NVMe,\nread in background from launch")
    line(ax, [(eng[1], (disk_y0 + disk_y1) / 2 - 0.02), (b[0], (disk_y0 + disk_y1) / 2 - 0.02)],
         color=ORANGE, lw=LW_BOX)
    # C acts on both vLLM processes: a bracket over the two
    cx_, bl, br, by = 4.15, api[1] - 0.10, eng[0] + 0.15, mid_y1 + 0.075
    ctag = tag(ax, cx_, mid_y1 + 0.24, "C", "start text-only", ha="center")
    line(ax, [(cx_, ctag[2]), (cx_, by)], color=ORANGE, lw=LW_BOX)
    line(ax, [(bl, mid_y1), (bl, by), (br, by), (br, mid_y1)], color=ORANGE, lw=LW_BOX)
    tag(ax, (api[0] + api[1]) / 2, mach_y0 + 0.12, "D", f"new machine ({fresh}): faster disk fill",
        ha="center")

    # autoscaler and the control path
    ax0, ax1 = 1.40, 4.40
    box(ax, ax0, top_y0, ax1 - ax0, top_y1 - top_y0, "autoscaler", "controller on a laptop",
        fill=BLUE_TINT, edge=BLUE)
    x1, x2, x3, x4 = 1.83, 2.62, 3.66, fx
    arrow(ax, [(x1, top_y0), (x1, up_y1)], color=BLUE, dashed=True)
    step(ax, x1, ctrl, 1)
    text(ax, x1 + 0.09, ctrl, "poll /metrics\n(queue length)", FS_SMALL, ha="left")
    arrow(ax, [(x2, top_y0), (x2, mach_y1)], color=BLUE, dashed=True)
    step(ax, x2, ctrl, 2)
    text(ax, x2 + 0.09, ctrl, f"EC2 API: start gpu1\n(boot {boot})", FS_SMALL, ha="left")
    arrow(ax, [(x3, top_y0), (x3, mid_y1)], color=BLUE, dashed=True)
    step(ax, x3, ctrl, 3)
    text(ax, x3 + 0.09, ctrl, "SSH: launch vLLM", FS_SMALL, ha="left")
    arrow(ax, [(ax0, (top_y0 + top_y1) / 2), (x4, (top_y0 + top_y1) / 2), (x4, up_y1)],
          color=BLUE, dashed=True)
    step(ax, x4, ctrl, 4)
    text(ax, x4 - 0.09, ctrl, "when /health answers:\nadd to endpoints file", FS_SMALL,
         ha="right")

    # legend (top right)
    lx, ly = 4.70, 2.60
    arrow(ax, [(lx, ly), (lx + 0.28, ly)])
    text(ax, lx + 0.36, ly, "request / data path", FS_SMALL, ha="left")
    arrow(ax, [(lx, ly - 0.13), (lx + 0.28, ly - 0.13)], color=BLUE, dashed=True)
    text(ax, lx + 0.36, ly - 0.13, "control path, steps in order", FS_SMALL, ha="left")
    tag(ax, lx + 0.09, ly - 0.26, "", "this work (A–D)")

    # time bar: vLLM start-up on gpu1, both rows on the same scale
    bx0, bx1 = g1x0, 5.74
    scale = (bx1 - bx0) / STOCK_TOTAL
    sy0, sy1 = 0.265, 0.47
    oy0, oy1 = 0.03, 0.135
    xs, xo = bx0, bx0
    small = []
    for s in stages:
        ws, wo = s["stock"] * scale, s["ours"] * scale
        ax.add_patch(Rectangle((xs, sy0), ws, sy1 - sy0, facecolor="white", edgecolor=GREY,
                               linewidth=LW_BOX, zorder=3))
        ax.add_patch(Rectangle((xo, oy0), wo, oy1 - oy0, facecolor=ORANGE_TINT,
                               edgecolor=ORANGE, linewidth=LW_BOX, zorder=3))
        ax.add_patch(Polygon([(xs, sy0), (xs + ws, sy0), (xo + wo, oy1), (xo, oy1)],
                             closed=True, facecolor=LIGHT, edgecolor="white", linewidth=0.5,
                             zorder=2))
        if s is stages[0]:  # CPU-side init: what is left once the rest is gone
            text(ax, xo + wo / 2, (oy0 + oy1) / 2, f"{s['ours']:.0f} s", FS_SMALL, zorder=4)
        if ws > 0.4:
            text(ax, xs + ws / 2, (sy0 + sy1) / 2 + 0.05, s["name"], FS_SMALL, zorder=4)
            text(ax, xs + ws / 2, (sy0 + sy1) / 2 - 0.055,
                 f"{s['stock']:.0f} → {s['ours']:.0f} s", FS_SMALL, zorder=4)
        else:
            small.append((xs + ws / 2, s))
        xs += ws
        xo += wo
    # the two short stages: labels to the right, the first one by a leader
    (gx, g), (kx, k) = small
    ly1 = sy1 + 0.045
    line(ax, [(gx, sy1), (gx, ly1), (bx1 + 0.06, ly1)], color=GREY, lw=LW_BOX)
    text(ax, bx1 + 0.09, ly1, f"{g['name']} {g['stock']:.0f} → {g['ours']:.0f} s", FS_SMALL,
         ha="left")
    line(ax, [(bx1, (sy0 + sy1) / 2), (bx1 + 0.06, (sy0 + sy1) / 2)], color=GREY, lw=LW_BOX)
    text(ax, bx1 + 0.09, (sy0 + sy1) / 2, f"{k['name']} {k['stock']:.0f} → {k['ours']:.0f} s",
         FS_SMALL, ha="left")
    text(ax, bx0 - 0.07, (sy0 + sy1) / 2, f"stock vLLM: {STOCK_TOTAL} s", FS, ha="right")
    text(ax, bx0 - 0.07, (oy0 + oy1) / 2, f"with A + B: {OURS_TOTAL} s", FS, ha="right",
         fontweight="bold")
    text(ax, 0.10, sy1, "vLLM start-up on gpu1", FS, ha="left", va="top", fontweight="bold")
    text(ax, 0.10, sy1 - 0.12, "model on disk,\npage cache emptied", FS_SMALL, ha="left",
         va="top", color=GREY)

    problems = check(fig, ax)
    if problems:
        raise SystemExit("architecture figure: " + "; ".join(problems))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches=None)
    plt.close(fig)
    return out


if __name__ == "__main__":
    print(draw().relative_to(ROOT))
