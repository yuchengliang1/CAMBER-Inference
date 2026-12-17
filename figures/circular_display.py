import numpy as np
from matplotlib.patches import Circle
from scipy.ndimage import gaussian_filter
from scipy.interpolate import LinearNDInterpolator
from scipy.optimize import minimize_scalar
from scipy.spatial import ConvexHull

INK = "#253642"
SPATIAL_MAP_SMOOTHING_PX = 4.0
SENSOR_PANEL_TITLE_SIZE = 12


def fitted_display_circle(xy, padding=0.012):
    """Return the vertically shifted circle enclosing projected sensors."""
    fit = minimize_scalar(
        lambda cy: np.max(np.hypot(xy[:, 0], xy[:, 1] - cy)),
        bounds=(-1, 1),
        method="bounded",
    )
    return fit.x, fit.fun + padding


def draw_map(
    ax, ids, xy, values, *, vmin, vmax, cmap, title, marker_size=4, title_weight="normal"
):
    unique, inverse = np.unique(xy, axis=0, return_inverse=True)
    channel_values = np.asarray(values)[ids]
    averaged = np.array([channel_values[inverse == k].mean() for k in range(len(unique))])
    center_y, radius = fitted_display_circle(xy)
    grid = np.linspace(-1.0, 1.0, 250)
    gx, gy = np.meshgrid(grid, grid)
    interpolation = LinearNDInterpolator(unique, averaged)
    zz = interpolation(gx, gy)
    # Preserve the sensor-supported field. Extend only the annulus between its
    # convex hull and the circular display edge, continuously from the hull.
    hull = unique[ConvexHull(unique).vertices]
    outside = ~np.isfinite(zz)
    query = np.column_stack((gx[outside], gy[outside]))
    nearest = np.empty_like(query)
    best_distance2 = np.full(len(query), np.inf)
    for start, end in zip(hull, np.roll(hull, -1, axis=0)):
        edge = end - start
        fraction = np.clip(((query - start) @ edge) / (edge @ edge), 0, 1)
        candidate = start + fraction[:, None] * edge
        distance2 = np.sum((query - candidate) ** 2, axis=1)
        closer = distance2 < best_distance2
        best_distance2[closer] = distance2[closer]
        nearest[closer] = candidate[closer]
    # Nudge hull-edge points inward to avoid roundoff returning NaNs.
    inner_edge = 0.999999 * nearest + 0.000001 * unique.mean(axis=0)
    boundary_values = interpolation(inner_edge[:, 0], inner_edge[:, 1])
    theta = np.arctan2(query[:, 1] - center_y, query[:, 0])
    edge_query = np.column_stack((radius * np.cos(theta), center_y + radius * np.sin(theta)))
    distances2 = np.sum((edge_query[:, None, :] - unique[None, :, :]) ** 2, axis=2)
    weights = np.exp(-0.5 * distances2 / 0.27**2)
    edge_values = (weights @ averaged) / weights.sum(axis=1)
    gap = radius - np.hypot(nearest[:, 0], nearest[:, 1] - center_y)
    fraction = np.clip(np.sqrt(best_distance2) / np.maximum(gap, 0.01), 0, 1)
    zz[outside] = (1 - fraction) * boundary_values + fraction * edge_values
    inside_circle = gx**2 + (gy - center_y) ** 2 <= radius**2
    # Linear interpolation is reliable for sparse sensors but leaves visible
    # triangulation facets. Apply a light display-only blur to soften those
    # transitions; the sensor values and all downstream analyses stay intact.
    zz = gaussian_filter(zz, sigma=SPATIAL_MAP_SMOOTHING_PX, mode="nearest")
    if not np.isfinite(zz[inside_circle]).all():
        raise ValueError("Circular map has an unfilled pixel")
    if (
        zz[inside_circle].min() < averaged.min() - 1e-6
        or zz[inside_circle].max() > averaged.max() + 1e-6
    ):
        raise ValueError("Circular map exceeds the displayed sensor range")
    image = ax.imshow(
        zz,
        origin="lower",
        extent=(-1.0, 1.0, -1.0, 1.0),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        interpolation="bilinear",
        zorder=-1,
        rasterized=True,
    )
    boundary = Circle((0, center_y), radius, fill=False, edgecolor=INK, linewidth=0.8, zorder=5)
    ax.add_patch(boundary)
    image.set_clip_path(boundary)
    ax.scatter(xy[:, 0], xy[:, 1], s=marker_size, c=INK, alpha=0.65, zorder=3)
    top = center_y + radius
    ax.annotate(
        "Anterior",
        xy=(0, top + 0.20),
        xytext=(0, top + 0.06),
        ha="center",
        va="center",
        fontsize=6.5,
        arrowprops={"arrowstyle": "->", "color": INK, "lw": 0.8},
    )
    ax.set_xlim(-0.92, 0.92)
    ax.set_ylim(-1.03, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=SENSOR_PANEL_TITLE_SIZE, fontweight=title_weight, pad=4)
    return image
