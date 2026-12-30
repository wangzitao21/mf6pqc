"""Reproduce manuscript figure 5 from saved model results."""

import sys
from pathlib import Path

import contourpy
import flopy
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D

CASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CASE_DIR.parents[1]))
from examples.plot_utils import colorbar_style, panel, require_output, save_paper_png, saved_frame

INPUT_DIR = CASE_DIR / "input_data"
OUTPUT_DIR = CASE_DIR / "output"
SIMULATION_DIR = CASE_DIR / "simulation"

W = 160 / 25.4  # inches
HYDRAULIC_HEIGHT = 50  # pt, versus 36 pt for the individual chemical fields
PAGE_W, PAGE_H = W * 72, 351 + HYDRAULIC_HEIGHT
LEFT, RIGHT = 27, PAGE_W - 10
INK = "#172332"
RING = "#12599E"
SOURCE = "#BE282B"
HALO = "#FFFFFF"
HEAD_LEVELS = np.arange(3.2, 5.0, 0.3)
MARKER_SIZE = 2.88
MARKER_EDGE = 0.70
LINE_WIDTH = 0.69
SOURCE_WIDTH = 0.8
SOURCE_DASH = (0, (2.2, 1.4))


def load_run():
    raw = np.load(OUTPUT_DIR / "results.npy", allow_pickle=False)
    headings = (OUTPUT_DIR / "results_headings.txt").read_text(encoding="utf-8-sig").splitlines()
    times = np.load(OUTPUT_DIR / "results_times.npy")
    idx = saved_frame(times, 500)
    ref = np.load(INPUT_DIR / "PHT3D_10_results.npy", allow_pickle=False)
    data = {k: ref[k] for k in ref.dtype.names}
    data.update(x_m=(np.arange(80) + 0.5) * 2.5, y_m=50 - (np.arange(40) + 0.5) * 1.25)
    data["K_m_d"] = np.load(INPUT_DIR / "hk.npy", allow_pickle=False).reshape(40, 80)
    data["source_mask"] = (np.load(INPUT_DIR / "benzene_napl.npy").reshape(40, 80) > 0) | (
        np.load(INPUT_DIR / "toluene_napl.npy").reshape(40, 80) > 0
    )
    data["chemical_names"] = np.array(
        [
            "Benzene",
            "Toluene",
            "Oxygen",
            "Nitrate",
            "Sulfate",
            "Methane",
            "DIC",
            "Goethite",
            "Pyrite",
            "Calcite",
            "pH",
            "Ca",
        ]
    )
    data["chemical_fields"] = np.stack(
        [raw[idx, headings.index(n)].reshape(40, 80) for n in data["chemical_names"]]
    )
    with flopy.utils.HeadFile(SIMULATION_DIR / "gwf_model.hds", precision="double") as hf:
        data["head_m"] = hf.get_data(totim=500)[0]
    return data


def box(x, top, width, height):
    """以页面左上角为原点指定绘图区，避免导出后再移动图层。"""
    return x / PAGE_W, 1 - (top + height) / PAGE_H, width / PAGE_W, height / PAGE_H


def contours(x, y, field, levels):
    """保留每个级别的全部独立等值线，包括短线、小闭环及边界处的开曲线。"""
    gen = contourpy.contour_generator(x=x, y=y, z=field, name="mpl2014", line_type="SeparateCode")
    return [line for level in levels for line in gen.lines(level)[0] if len(line) >= 2]


def on_contour(lines, shape_pt, gap_pt):
    """以纸面弧长为间隔，在 PHT3D 等值线上取点，不改变曲线位置。"""
    scale = np.asarray(shape_pt) / [200.0, 50.0]
    points = []
    for line in lines:
        delta = np.diff(line, axis=0) * scale
        length = np.hypot(delta[:, 0], delta[:, 1])
        keep = np.r_[True, length > 0]
        s = np.r_[0.0, np.cumsum(length)][keep]
        if s[-1] == 0:
            continue
        if not np.all(np.diff(s) > 0):
            raise ValueError("Contour arc lengths must increase strictly")
        xy = line[keep]
        count = max(1, int(np.rint(s[-1] / gap_pt)))
        # 短闭环至少留一个点。狭窄回折段避免两个圆圈压在一起。
        offsets = (np.arange(count) + 0.5) * (s[-1] / count)
        if count == 1 and np.allclose(xy[0], xy[-1]):
            offsets[0] = 0.25 * s[-1]
        samples = np.column_stack([np.interp(offsets, s, col) for col in xy.T])
        selected = []
        for point in samples:
            if all(np.linalg.norm((point - q) * scale) >= MARKER_SIZE * 1.35 for q in selected):
                selected.append(point)
        points.extend(selected)
    return np.asarray(points).reshape(-1, 2)


def comparison(ax, d, field, ref, levels, source, gap=8.3):
    """连续线和空心圆分别取自两套模拟，无人工错位。"""
    x, y = d["x_m"], d["y_m"]
    model = contours(x, y, field, levels)
    reference = contours(x, y, ref, levels)
    p = ax.get_position()
    points = on_contour(reference, [p.width * PAGE_W, p.height * PAGE_H], gap)
    line = LineCollection(model, colors=INK, linewidths=LINE_WIDTH, zorder=3)
    line.set_path_effects([pe.withStroke(linewidth=1.65, foreground=HALO)])
    ax.add_collection(line)
    border = LineCollection(
        source,
        colors=SOURCE,
        linestyles=SOURCE_DASH,
        linewidths=SOURCE_WIDTH,
        zorder=4,
        joinstyle="round",
    )
    border.set_path_effects([pe.withStroke(linewidth=1.95, foreground=HALO)])
    ax.add_collection(border)
    # 只给圆环描白边，圆心保持透明，重合处仍能看见实线。
    for color, rim in [(HALO, 0.53), (RING, 0)]:
        ax.plot(
            *points.T,
            linestyle="none",
            marker="o",
            markersize=MARKER_SIZE + rim,
            markerfacecolor="none",
            markeredgecolor=color,
            markeredgewidth=MARKER_EDGE + rim,
            zorder=5,
            clip_on=False,
        )
    ax.set(xlim=(0, 200), ylim=(0, 50))
    return points


def mark_calcite_loop(ax, d, field, ref, level, points):
    """仅在两组数据确实不同且该小闭环只采到一个圆点时作提示。"""
    # 500 d 时，x 约 70 m 的两个相邻网格在 PHT3D 中达到图示阈值。
    x, y = np.meshgrid(d["x_m"], d["y_m"])
    window = (x > 64) & (x < 77) & (y > 8) & (y < 14)
    if not np.any(ref[window] >= level) or np.any(field[window] >= level):
        return
    px, py = points.T
    target = points[(px > 64) & (px < 77) & (py > 8) & (py < 14)]
    if len(target) == 1:
        ax.annotate(
            "Contour in\nPHT3D only",
            xy=target[0],
            xytext=(100, 30),
            color=INK,
            fontsize=6.85,
            linespacing=1.15,
            va="center",
            ha="left",
            zorder=6,
            arrowprops=dict(
                arrowstyle="->",
                color=INK,
                lw=0.65,
                shrinkA=2,
                shrinkB=3.4,
                mutation_scale=7,
                relpos=(0, 0.4),
            ),
        )


def chemical_bar(fig, ax, im, unit, ticks):
    rect = ax.get_position()
    cax = fig.add_axes([rect.x0, rect.y0 - 18.7 / PAGE_H, rect.width, 4.5 / PAGE_H])
    bar = colorbar_style(fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks))
    bar.ax.tick_params(labelsize=7.15, pad=1.3)
    bar.set_label(unit, fontsize=7.6, labelpad=1.2)
    bar.ax.axvline(ticks[1], color="black", lw=0.9)
    return bar


def figure_05(d):
    """用 ex010 的原始网格、源区掩膜和同一时刻两组结果生成图 5。"""
    fig = plt.figure(figsize=(W, PAGE_H / 72))
    source = contours(d["x_m"], d["y_m"], d["source_mask"].astype(float), [0.5])
    width = RIGHT - LEFT
    a = fig.add_axes(box(LEFT, 17, width, HYDRAULIC_HEIGHT))
    im = a.imshow(
        d["K_m_d"],
        extent=(0, 200, 0, 50),
        origin="upper",
        aspect="auto",
        interpolation="nearest",
        cmap="cividis",
        norm=LogNorm(2, 10),
    )
    comparison(a, d, d["head_m"], d["reference_head_m"], HEAD_LEVELS, source, gap=9)
    a.set(xticks=[0, 100, 200], yticks=[0, 25, 50])
    a.set_xlabel("$x$ (m)", labelpad=2)
    a.set_ylabel("$y$ (m)", labelpad=2)
    panel(a, "a", f"Hydraulic setting at {float(d['reference_time_d']):g} d")

    # The conductivity key and the three contour symbols share one row below a.
    key_top = 17 + HYDRAULIC_HEIGHT + 22
    kax = fig.add_axes(box(LEFT + 42, key_top, 66, 4.5))
    kbar = colorbar_style(fig.colorbar(im, cax=kax, orientation="horizontal", ticks=[2, 4, 10]))
    kbar.set_ticklabels(["2", "4", "10"])
    key_y = 1 - (key_top + 6) / PAGE_H
    fig.text(LEFT / PAGE_W, key_y, "$K$ (m d$^{-1}$)", va="center", fontsize=7.8)
    handles = [
        Line2D([], [], color=INK, lw=LINE_WIDTH, label="MF6PQC contour"),
        Line2D(
            [],
            [],
            color=RING,
            lw=0,
            ls="none",
            marker="o",
            mfc="none",
            ms=3.3,
            mew=MARKER_EDGE,
            label="PHT3D contour points",
        ),
        Line2D([], [], color=SOURCE, ls=SOURCE_DASH, lw=SOURCE_WIDTH, label="Source boundary"),
    ]
    fig.legend(
        handles=handles,
        loc="center right",
        ncol=3,
        bbox_to_anchor=(RIGHT / PAGE_W, key_y),
        handlelength=2.5,
        handletextpad=0.55,
        numpoints=3,
        columnspacing=1.3,
        borderaxespad=0,
        borderpad=0,
        fontsize=8.05,
    )
    cmaps = {
        "warm": ["#FBF8F0", "#E5BC83", "#A7513F"],
        "teal": ["#F4F8F4", "#94C4B5", "#286774"],
        "blue": ["#F4F7FA", "#9DBDD1", "#395F89"],
        "plum": ["#F8F4F8", "#BEA8C9", "#6C4D7A"],
    }
    cmaps = {k: LinearSegmentedColormap.from_list(k, v) for k, v in cmaps.items()}
    style = {
        "Benzene": ("warm", 0, 8, 2),
        "Toluene": ("warm", 0, 1, 0.3),
        "Oxygen": ("teal", 0, 0.5, 0.25),
        "Nitrate": ("teal", 0, 5, 2),
        "Sulfate": ("teal", 0, 3.2, 1.5),
        "Methane": ("warm", 0, 14, 5),
        "DIC": ("blue", 8, 24, 16),
        "Goethite": ("plum", 0, 1.1, 0.5),
        "Pyrite": ("plum", 0, 1.2, 0.5),
        "Calcite": ("plum", 0.999, 1.005, 1.002),
        "pH": ("blue", 6.45, 6.85, 6.65),
        "Ca": ("blue", 2.2, 4.5, 3.5),
    }
    # 共享物理尺度和面板间距，横向色标包含对应的等值线阈值。
    nrows, ncols = 3, 4
    if len(d["chemical_names"]) != nrows * ncols:
        raise ValueError("Expected the twelve fields b–m")
    chem_top, chem_height, pitch, gap = key_top + 31, 36, 91, 21
    chem_width = (RIGHT - LEFT - (ncols - 1) * gap) / ncols
    gs = fig.add_gridspec(
        nrows,
        ncols,
        left=LEFT / PAGE_W,
        right=RIGHT / PAGE_W,
        top=1 - chem_top / PAGE_H,
        bottom=1 - (chem_top + (nrows - 1) * pitch + chem_height) / PAGE_H,
        wspace=gap / chem_width,
        hspace=pitch / chem_height - 1,
    )
    for i, name in enumerate(d["chemical_names"]):
        ax = fig.add_subplot(gs[i // ncols, i % ncols])
        scale = 1 if name in ["pH", "Calcite"] else 1000000.0 if name == "Nitrate" else 1000
        unit = (
            "pH"
            if name == "pH"
            else (
                "mol L$^{-1}$ bulk"
                if name == "Calcite"
                else (
                    "µmol kg$^{-1}$ water"
                    if name == "Nitrate"
                    else (
                        "mmol L$^{-1}$ bulk"
                        if name in ["Goethite", "Pyrite"]
                        else "mmol kg$^{-1}$ water"
                    )
                )
            )
        )
        field = d["chemical_fields"][i] * scale
        ref = d["reference_chemical_fields"][i] * scale
        pal, lo, hi, level = style[name]
        im = ax.imshow(
            field,
            extent=(0, 200, 0, 50),
            origin="upper",
            aspect="auto",
            interpolation="nearest",
            cmap=cmaps[pal],
            vmin=lo,
            vmax=hi,
        )
        points = comparison(ax, d, field, ref, [level], source)
        if name == "Calcite":
            mark_calcite_loop(ax, d, field, ref, level, points)
        ax.set(xticks=[0, 100, 200], yticks=[0, 50])
        ax.tick_params(pad=1.7, labelsize=7.15)
        if i % ncols == 0:
            ax.set_ylabel("$y$ (m)", labelpad=2)
        panel(ax, chr(98 + i), str(name), pad=7.4)
        chemical_bar(fig, ax, im, unit, [lo, level, hi])
    fig.text((LEFT + RIGHT) / (2 * PAGE_W), 15 / PAGE_H, "$x$ (m)", ha="center", fontsize=8.5)
    return fig


def main():
    require_output(OUTPUT_DIR / "results.npy")
    profiles = load_run()
    save_paper_png(OUTPUT_DIR / "ex010.png", figure_05, profiles)


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
