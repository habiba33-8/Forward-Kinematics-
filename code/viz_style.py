"""Shared plotting style and a small arm-drawing helper for all figures."""

from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from franka_model import Q_MIN, Q_MAX, rot_z, trans_z
from fk_dh import fk_frames, link_points

# ---------------------------------------------------------------------------
# Palette and global style
# ---------------------------------------------------------------------------
INK = "#16213e"
BLUE = "#2f5d9e"
TEAL = "#2a9d8f"
ORANGE = "#e76f51"
GOLD = "#e9a13b"
PURPLE = "#6a4c93"
GREY = "#8d99ae"
RED = "#c1121f"
GREEN = "#3a7d44"

JOINT_COLORS = [BLUE, TEAL, ORANGE, GOLD, PURPLE, "#3d5a80", "#7f5539"]
ACCENT = "#b5179e"
ACCENT2 = BLUE
ACCENT3 = TEAL


def apply_style():
    plt.rcParams.update({
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "semibold",
        "axes.labelsize": 10,
        "axes.edgecolor": "#4a4a4a",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#d9d9d9",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.7,
        "legend.frameon": False,
        "legend.fontsize": 9,
        "xtick.color": "#333333",
        "ytick.color": "#333333",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.bbox": "tight",
    })


# ---------------------------------------------------------------------------
# Arm geometry for drawing
# ---------------------------------------------------------------------------
def gripper_points(q, width: float):
    """Return (left finger, right finger) segments in the base frame.

    Each entry is a 2x3 array: the finger root and the finger tip.
    """
    frames = fk_frames(q)
    T_hand = frames[8]          # flange = panda_link8 = hand mounting frame
    T_hand = T_hand @ rot_z(-np.pi / 4)   # hand frame orientation
    R, p = T_hand[:3, :3], T_hand[:3, 3]
    z_root, z_tip = 0.0584, 0.1034
    half = width / 2.0 + 0.008
    fingers = []
    for s in (+1, -1):
        root = p + R @ np.array([0.0, s * half, z_root])
        tip = p + R @ np.array([0.0, s * half, z_tip])
        fingers.append(np.vstack([root, tip]))
    return fingers


def draw_arm(ax, q, width: float = 0.04, link_lw: float = 5.0, joint_size: float = 26,
             color=INK, joint_color=ORANGE, gripper_color=TEAL, alpha=1.0,
             label_base=False):
    """Draw the Panda arm (links, joints, gripper) in a 3D axes."""
    P = link_points(q)
    # base plate
    base_mark, = ax.plot([0], [0], [0], marker="s", ms=9, color=GREY, alpha=alpha)
    base_mark.set_zorder(2)
    for i in range(len(P) - 1):
        ax.plot(*zip(P[i], P[i + 1]), color=color, lw=link_lw, alpha=alpha,
                solid_capstyle="round", zorder=3)
    for f in gripper_points(q, width):
        ax.plot(f[:, 0], f[:, 1], f[:, 2], color=gripper_color, lw=3.0, alpha=alpha,
                solid_capstyle="round", zorder=4)
    # joint origins drawn last and above the links so they stay visible
    ax.scatter(P[1:-1, 0], P[1:-1, 1], P[1:-1, 2], s=joint_size, color=joint_color,
               depthshade=False, alpha=alpha, edgecolors="white", linewidths=0.6, zorder=12)
    ax.scatter([P[-1, 0]], [P[-1, 1]], [P[-1, 2]], s=30, color=ACCENT, depthshade=False,
               alpha=alpha, edgecolors="white", linewidths=0.6, zorder=13)
    if label_base:
        ax.text(0, 0, -0.06, "base", color=GREY, fontsize=8, ha="center")


def style_3d_axes(ax, lim_xy=(-0.45, 0.90), lim_z=(0.0, 0.92), labels=True):
    ax.set_xlabel("x [m]" if labels else "")
    ax.set_ylabel("y [m]" if labels else "")
    ax.set_zlabel("z [m]" if labels else "")
    ax.set_xlim(*lim_xy)
    ax.set_ylim(*lim_xy)
    ax.set_zlim(*lim_z)
    ax.set_box_aspect((1, 1, 0.85))
    ax.view_init(elev=24, azim=-58)
    ax.grid(True, alpha=0.5)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_facecolor((1, 1, 1, 1))
        pane.pane.set_edgecolor("#dddddd")
    ax.tick_params(labelsize=8)


def draw_table(ax, xlim=(0.0, 0.9), ylim=(-0.45, 0.45), z=0.0, color="#e8e2d6"):
    """A flat table surface under the robot."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    quad = [[(xlim[0], ylim[0], z), (xlim[1], ylim[0], z),
             (xlim[1], ylim[1], z), (xlim[0], ylim[1], z)]]
    poly = Poly3DCollection(quad, facecolor=color, edgecolor="#cfc7b8", linewidth=0.8, alpha=0.9)
    ax.add_collection3d(poly)


def draw_box(ax, center, hx, hy, hz, color, lw=1.4, alpha=0.9, zorder=5):
    """Wireframe box (12 edges) drawn as one line with NaN breaks."""
    cx, cy, cz = center
    xs = (cx - hx, cx + hx)
    ys = (cy - hy, cy + hy)
    zs = (cz - hz, cz + hz)
    X, Y, Z = [], [], []
    def seg(a, b, c):
        X.extend(list(a) + [np.nan]); Y.extend(list(b) + [np.nan]); Z.extend(list(c) + [np.nan])
    for z in zs:
        seg((xs[0], xs[1]), (ys[0], ys[0]), (z, z))
        seg((xs[1], xs[1]), (ys[0], ys[1]), (z, z))
        seg((xs[1], xs[0]), (ys[1], ys[1]), (z, z))
        seg((xs[0], xs[0]), (ys[1], ys[0]), (z, z))
    for x in xs:
        for y in ys:
            seg((x, x), (y, y), (zs[0], zs[1]))
    line, = ax.plot(X, Y, Z, color=color, lw=lw, alpha=alpha)
    line.set_zorder(zorder)
    return line


def autoscale_3d(ax, points, margin=0.06, min_span=0.12, z_floor=0.0):
    """Set 3-D limits from a point cloud so the motion fills the axes."""
    p = np.asarray(points, float).reshape(-1, 3)
    lo, hi = p.min(axis=0), p.max(axis=0)
    span = np.maximum(hi - lo, min_span)
    c = (lo + hi) / 2
    half = span.max() / 2 * (1 + margin)
    ax.set_xlim(c[0] - half, c[0] + half)
    ax.set_ylim(c[1] - half, c[1] + half)
    ax.set_zlim(max(z_floor, c[2] - half * 0.8), c[2] + half * 0.8)
    ax.set_box_aspect((1, 1, 1))
