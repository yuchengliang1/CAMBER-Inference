import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.path import Path as PlotPath
from matplotlib.patches import PathPatch

from .circular_display import draw_map, INK


def maps(values, names, classes, xy, valid, save_to):
    displayed = np.concatenate([values[m][:, valid[m]].ravel() for m in range(2)])
    lim = max(4.5, np.ceil(2 * np.max(np.abs(displayed))) / 2)
    midpoint = float(np.median(displayed))
    scale = TwoSlopeNorm(vmin=-lim, vcenter=midpoint, vmax=lim)
    # Both halves use matching colors, with white at the shared empirical median.
    offsets = np.array([-1.0, -2 / 3, -1 / 3, -1 / 9, 0.0, 1 / 9, 1 / 3, 2 / 3, 1.0])
    strengths = np.array([-1.0, -0.79, -0.53, -0.24, 0.0, 0.24, 0.53, 0.79, 1.0])
    base = plt.get_cmap("RdBu_r")
    stops = [
        ((x + 1) / 2, "white" if x == 0 else base((v + 1) / 2)) for x, v in zip(offsets, strengths)
    ]
    palette = LinearSegmentedColormap.from_list("sensor_occlusion", stops, N=257)
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 9,
            "axes.linewidth": 0.7,
        }
    )
    width, height = np.nextafter(1656 / 180, np.inf), 1095 / 180
    fig = plt.figure(figsize=(width, height), dpi=180, facecolor="white")
    centers = [0.210, 0.525, 0.840]
    for m, (yc, rad) in enumerate([(0.748, 0.142), (0.307, 0.151)]):
        for c, xc in enumerate(centers):
            # Head radii, panel centers and labels follow the manuscript PNG.
            h = rad * 2.32
            w = h * height / width
            ax = fig.add_axes([xc - w / 2, yc - h / 2, w, h])
            ids = np.flatnonzero(valid[m])
            im = draw_map(
                ax,
                ids,
                xy[m, ids],
                values[m, c],
                vmin=-lim,
                vmax=lim,
                cmap=palette,
                title="",
                marker_size=4.0,
            )
            im.set_norm(scale)
            for ann in list(ax.texts):
                ann.remove()
            boundary = ax.patches[0]
            cy = boundary.center[1]
            r = boundary.radius
            boundary.set_linewidth(0.7)
            ax.collections[0].set_color("black")
            ax.collections[0].set_alpha(1.0)
            ax.collections[0].set_linewidth(0.25)
            ax.plot(
                np.array([-0.089, 0, 0.089]) * r,
                cy + r * np.array([0.997, 1.111, 0.997]),
                color=INK,
                linewidth=0.7,
                clip_on=False,
            )
            for sign in (-1, 1):
                vertices = np.array(
                    [
                        [0.981, 0.218],
                        [1.055, 0.284],
                        [1.092, 0.168],
                        [1.089, 0.094],
                        [1.143, 0.020],
                        [1.129, -0.076],
                        [1.088, -0.118],
                        [1.099, -0.196],
                        [1.055, -0.276],
                        [0.981, -0.22],
                    ]
                )
                vertices[:, 0] *= sign * r
                vertices[:, 1] = cy + vertices[:, 1] * r
                ax.add_patch(
                    PathPatch(
                        PlotPath(vertices, [PlotPath.MOVETO] + [PlotPath.CURVE4] * 9),
                        fill=False,
                        edgecolor=INK,
                        linewidth=0.7,
                        clip_on=False,
                    )
                )
            ax.set_xlim(-1.16 * r, 1.16 * r)
            ax.set_ylim(cy - 1.16 * r, cy + 1.16 * r)
            fig.text(
                xc,
                [0.965, 0.524][m],
                classes[c],
                ha="center",
                va="center",
                fontsize=9.5,
                weight="bold",
            )
        fig.text(
            0.024,
            yc + 0.032,
            ["EEG", "MEG"][m],
            rotation=90,
            ha="center",
            va="center",
            weight="bold",
            fontsize=10,
        )
    cax = fig.add_axes([0.290, 0.081, 0.450, 0.022])
    bar = fig.colorbar(im, cax=cax, orientation="horizontal")
    spacing = 1 if lim <= 5 else (2 if lim <= 10 else 5)
    bound = int(lim // spacing) * spacing
    bar.set_ticks(list(range(-bound, bound + 1, spacing)))
    bar.ax.tick_params(labelsize=8, length=3, pad=1.5)
    bar.set_label(
        "Decrease in true-class probability (percentage points)", fontsize=8.3, labelpad=1
    )
    bar.ax.set_title(f"White = pooled median ({midpoint:+.2f} pp)", fontsize=8.3, pad=3)
    fig.savefig(save_to, dpi=180, facecolor="white")
    fig.savefig(save_to.with_suffix(".pdf"), dpi=180, facecolor="white")
    plt.close(fig)
    return float(lim), midpoint
