"""PNG export for the examples and the shared manuscript plot styling."""

import io
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import ScaledTranslation
from PIL import Image

BASE_STYLE = {
    "font.family": "Arial",
    "font.size": 8.1,
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "mathtext.sf": "Arial",
    "mathtext.fallback": "stixsans",
    "text.hinting": "none",
    "axes.labelsize": 8,
    "axes.titlesize": 8.4,
    "axes.labelpad": 2.0,
    "axes.linewidth": 0.63,
    "axes.edgecolor": "black",
    "axes.facecolor": "none",
    "axes.axisbelow": True,
    "figure.facecolor": "none",
    "savefig.transparent": True,
    "savefig.pad_inches": 0,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "path.simplify": False,
    **{f"axes.spines.{side}": True for side in ("left", "right", "top", "bottom")},
    **{
        f"{axis}tick.{k}": v
        for axis in "xy"
        for k, v in {
            "labelsize": 7.4,
            "direction": "in",
            "major.size": 2.5,
            "major.pad": 2.3,
            "major.width": 0.6,
            "minor.width": 0.5,
        }.items()
    },
    "xtick.top": False,
    "ytick.right": False,
    "xtick.bottom": True,
    "ytick.left": True,
    "xtick.labeltop": False,
    "ytick.labelright": False,
}


def panel(ax, letter, title, *, pad=5, gap=11, size=8.4, color=None):
    """Align the letter and the regular-weight title on a common baseline."""
    ax.set_gid(letter)
    for x, text, font, weight in [(0, letter, 9.6, "bold"), (gap, title, size, "normal")]:
        tr = ax.transAxes + ScaledTranslation(x / 72, pad / 72, ax.figure.dpi_scale_trans)
        ax.text(
            0,
            1,
            text,
            transform=tr,
            fontsize=font,
            fontweight=weight,
            ha="left",
            va="baseline",
            color=color,
        )


def colorbar_style(cb):
    cb.outline.set(visible=True, edgecolor="black", linewidth=0.55)
    cb.ax.tick_params(
        which="both", direction="out", color="black", pad=1.6, length=2.1, width=0.55, labelsize=7.4
    )
    cb.ax.minorticks_off()
    if cb.solids is not None:
        cb.solids.set_rasterized(False)
        cb.solids.set_edgecolor("face")
        cb.solids.set_linewidth(0.1)
    return cb


def line_grid(ax):
    """Major x and y gridlines below curves and open markers."""
    ax.set_axisbelow(True)
    ax.grid(False, which="both", axis="both")
    ax.grid(True, which="major", axis="both", linestyle="--", linewidth=0.4, color="#CFD6DD")


def require_output(*files: Path) -> None:
    """Report missing run products before attempting to plot any figure."""
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing model output: {path}. Generate the results with this case's run.py first."
            )


def saved_frame(times, target: float) -> int:
    """Find one saved frame at the requested time, allowing for round-off."""
    matches = np.flatnonzero(np.isclose(times, target, rtol=1e-9, atol=1e-7))
    if matches.size != 1:
        raise ValueError(f"Expected one saved frame at time {target:g}, found {matches.size}")
    return int(matches[0])


def save_png(fig, path: Path):
    """Save one benchmark figure without opening a GUI."""
    try:
        path.parent.mkdir(exist_ok=True, parents=True)
        fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.10, facecolor="white")
    finally:
        plt.close(fig)
    print(path)


def _paper_pixels(fig):
    """Match the manuscript's 160 mm, 600 dpi export, including the extent of strokes."""
    width_mm, dpi = 160, 600
    fig.canvas.draw()
    # The working area only protects markers and outlines during measurement.
    # It is discarded before writing either file.
    box = fig.get_tightbbox(fig.canvas.get_renderer()).padded(3 / 72)
    target = int(width_mm * dpi / 25.4)
    resolution = max(600, int(np.ceil((target + 80) / box.width)))
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, bbox_inches=box, pad_inches=0, dpi=resolution)
    with Image.open(buf) as raw:
        left, top, right, bottom = raw.getchannel("A").getbbox()
        if left == 0 or top == 0 or right == raw.width or bottom == raw.height:
            raise ValueError("Content touches the working canvas")
        pixels = raw.crop((left, top, right, bottom))
    if pixels.width != target:
        height = round(target * pixels.height / pixels.width)
        pixels = pixels.resize((target, height), Image.Resampling.LANCZOS)
    return pixels.crop(pixels.getchannel("A").getbbox())


def save_paper_png(path: Path, draw, *args, style=None):
    """Draw with the same style through layout, measurement and final rasterization."""
    path.parent.mkdir(exist_ok=True, parents=True)
    with mpl.rc_context({**BASE_STYLE, **(style or {})}):
        fig = draw(*args)
        try:
            pixels = _paper_pixels(fig)
            pixels.save(path, dpi=(600, 600))
        finally:
            plt.close(fig)
    print(path)
