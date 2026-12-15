"""
Dataset loading, descriptive analysis and forward-kinematics validation.

Reads source_demos.hdf5 (14 Franka pick-and-place demonstrations, Isaac Lab),
writes summary tables to results/ and figures to figures/.

Run:  python3 dataset_analysis.py
"""

from __future__ import annotations

import json
import os

import h5py
import numpy as np

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d import Axes3D

from franka_model import (
    Q_MIN, Q_MAX, DQ_MAX, quat_wxyz_to_matrix, rotvec, N_JOINTS,
)
from fk_dh import fk, fk_frames
from fk_geometric import fk_geometric
from fk_algebraic import fk_algebraic
from fk_jacobian import manipulability, condition_number
import viz_style as vs

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
#: The dataset file: looked for in the project root first, then one level above it.
_CANDIDATES = [os.path.join(ROOT, "source_demos.hdf5"),
               os.path.join(os.path.dirname(ROOT), "source_demos.hdf5")]
DATA = next((p for p in _CANDIDATES if os.path.exists(p)), _CANDIDATES[0])
FIG = os.path.join(ROOT, "figures")
RES = os.path.join(ROOT, "results")

#: Recording period of one stored sample: simulation dt = 1/60 s with
#: decimation 2, so one control step lasts 2/60 s.
DT = 2.0 / 60.0


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_demos(path: str = DATA) -> dict:
    """Load every demonstration into a dict of numpy arrays."""
    demos = {}
    with h5py.File(path, "r") as f:
        names = sorted(f["data"].keys(), key=lambda s: int(s.split("_")[1]))
        for name in names:
            g = f[f"data/{name}"]
            o = g["obs"]
            demos[name] = {
                "joint_pos": o["joint_pos"][:].astype(np.float64),
                "joint_vel": o["joint_vel"][:].astype(np.float64),
                "eef_pos": o["eef_pos"][:].astype(np.float64),
                "eef_quat": o["eef_quat"][:].astype(np.float64),
                "cube_pos": o["cube_pos"][:].astype(np.float64),
                "box_pos": o["box_pos"][:].astype(np.float64),
                "actions": g["actions"][:].astype(np.float64),
                "processed_actions": g["processed_actions"][:].astype(np.float64),
            }
            # camera frames are only read for a few indices on demand
    return demos


def camera_frame(path: str, demo: str, idx: int, cam: str = "table_cam") -> np.ndarray:
    with h5py.File(path, "r") as f:
        return f[f"data/{demo}/obs/{cam}"][idx]


# ---------------------------------------------------------------------------
# Forward-kinematics validation
# ---------------------------------------------------------------------------
def validate_fk(demos: dict) -> dict:
    """Compare all three closed-form routes with the logged end-effector poses.

    The dataset logs joint angles and the resulting end-effector pose, so the
    recorded pose is an independent reference: if the model is right, each
    route reproduces it to the precision of the recording.
    """
    routes = {"dh": fk, "geometric": fk_geometric, "algebraic": fk_algebraic}
    per_demo = {}
    pos_err = {k: [] for k in routes}
    rot_err = {k: [] for k in routes}
    flange_err, noyaw_rot_err = [], []

    for name, d in demos.items():
        q = d["joint_pos"][:, :N_JOINTS]
        p_ref = d["eef_pos"]
        R_ref = np.array([quat_wxyz_to_matrix(qu) for qu in d["eef_quat"]])
        n = len(q)
        demo_err = {k: np.zeros((n, 3)) for k in routes}
        demo_rot = {k: np.zeros(n) for k in routes}
        f_err = np.zeros(n)
        ny_err = np.zeros(n)
        for t in range(n):
            frames = fk_frames(q[t])
            for k, route in routes.items():
                T = route(q[t])
                demo_err[k][t] = T[:3, 3] - p_ref[t]
                demo_rot[k][t] = np.linalg.norm(rotvec(R_ref[t] @ T[:3, :3].T))
            f_err[t] = np.linalg.norm(frames[8][:3, 3] - p_ref[t])
            # tool frame without the -45 deg hand yaw
            T_ee = frames[-1]
            ny_err[t] = np.linalg.norm(
                rotvec(R_ref[t] @ (T_ee[:3, :3] @ vs.rot_z(np.pi / 4)[:3, :3]).T))

        per_demo[name] = {
            "samples": int(n),
            "mean_pos_err_mm": float(np.linalg.norm(demo_err["dh"], axis=1).mean() * 1e3),
            "max_pos_err_mm": float(np.linalg.norm(demo_err["dh"], axis=1).max() * 1e3),
        }
        for k in routes:
            pos_err[k].append(demo_err[k])
            rot_err[k].append(demo_rot[k])
        flange_err.append(f_err)
        noyaw_rot_err.append(ny_err)

    methods = {}
    for k in routes:
        e = np.concatenate(pos_err[k])
        r = np.concatenate(rot_err[k])
        nrm = np.linalg.norm(e, axis=1)
        methods[k] = {
            "mean_pos_err_mm": float(nrm.mean() * 1e3),
            "max_pos_err_mm": float(nrm.max() * 1e3),
            "rms_pos_err_mm": float(np.sqrt((nrm ** 2).mean()) * 1e3),
            "p95_pos_err_mm": float(np.percentile(nrm, 95) * 1e3),
            "mean_rot_err_deg": float(np.degrees(r).mean()),
            "max_rot_err_deg": float(np.degrees(r).max()),
            "mean_axis_err_mm": (e.mean(axis=0) * 1e3).round(4).tolist(),
        }

    dh = methods["dh"]
    summary = {
        "n_samples": int(sum(len(d["joint_pos"]) for d in demos.values())),
        "n_demos": len(demos),
        "methods": methods,
        # the DH route repeated at the top level: the report quotes these
        "mean_pos_err_mm": dh["mean_pos_err_mm"],
        "max_pos_err_mm": dh["max_pos_err_mm"],
        "rms_pos_err_mm": dh["rms_pos_err_mm"],
        "p95_pos_err_mm": dh["p95_pos_err_mm"],
        "mean_rot_err_deg": dh["mean_rot_err_deg"],
        "max_rot_err_deg": dh["max_rot_err_deg"],
        "mean_axis_err_mm": dh["mean_axis_err_mm"],
        "flange_only_mean_pos_err_mm": float(np.concatenate(flange_err).mean() * 1e3),
        "flange_only_max_pos_err_mm": float(np.concatenate(flange_err).max() * 1e3),
        "no_yaw_mean_rot_err_deg": float(np.degrees(np.concatenate(noyaw_rot_err)).mean()),
        "per_demo": per_demo,
    }
    return summary, np.concatenate(pos_err["dh"]), np.concatenate(rot_err["dh"])


# ---------------------------------------------------------------------------
# Descriptive statistics
# ---------------------------------------------------------------------------
def joint_stats(demos: dict) -> dict:
    rows = []
    q_all = np.concatenate([d["joint_pos"] for d in demos.values()], axis=0)
    v_all = np.concatenate([d["joint_vel"] for d in demos.values()], axis=0)
    for i in range(N_JOINTS):
        q = q_all[:, i]
        rows.append({
            "joint": f"q{i + 1}",
            "min_rad": float(q.min()),
            "max_rad": float(q.max()),
            "mean_rad": float(q.mean()),
            "std_rad": float(q.std()),
            "range_rad": float(q.max() - q.min()),
            "limit_lo_rad": float(Q_MIN[i]),
            "limit_hi_rad": float(Q_MAX[i]),
            "pct_of_range_used": float(100 * (q.max() - q.min()) / (Q_MAX[i] - Q_MIN[i])),
            "max_abs_vel_rad_s": float(np.abs(v_all[:, i]).max()),
            "vel_limit_rad_s": float(DQ_MAX[i]),
            "vel_limit_used_pct": float(100 * np.abs(v_all[:, i]).max() / DQ_MAX[i]),
        })
    grip = q_all[:, 7:9]
    extra = {
        "gripper_min": float(grip.min()),
        "gripper_max": float(grip.max()),
        "gripper_closed_fraction": float((grip[:, 0] < 0.02).mean()),
        "finger_symmetry_max_diff": float(np.abs(grip[:, 0] - grip[:, 1]).max()),
    }
    return {"per_joint": rows, "gripper": extra}


def episode_summary(demos: dict) -> dict:
    lengths = {k: int(len(v["joint_pos"])) for k, v in demos.items()}
    eef_speed = []
    for d in demos.values():
        eef_speed.append(np.linalg.norm(np.diff(d["eef_pos"], axis=0), axis=1) / DT)
    eef_speed = np.concatenate(eef_speed)
    ee = np.concatenate([d["eef_pos"] for d in demos.values()])
    cube = np.concatenate([d["cube_pos"] for d in demos.values()])
    box = np.concatenate([d["box_pos"] for d in demos.values()])
    return {
        "n_demos": len(demos),
        "total_samples": int(sum(lengths.values())),
        "min_len": int(min(lengths.values())),
        "max_len": int(max(lengths.values())),
        "mean_len": float(np.mean(list(lengths.values()))),
        "sample_period_s": DT,
        "mean_duration_s": float(np.mean(list(lengths.values())) * DT),
        "lengths": lengths,
        "eef_speed_mean_m_s": float(eef_speed.mean()),
        "eef_speed_max_m_s": float(eef_speed.max()),
        "eef_min": ee.min(axis=0).round(4).tolist(),
        "eef_max": ee.max(axis=0).round(4).tolist(),
        "cube_min": cube.min(axis=0).round(4).tolist(),
        "cube_max": cube.max(axis=0).round(4).tolist(),
        "box_min": box.min(axis=0).round(4).tolist(),
        "box_max": box.max(axis=0).round(4).tolist(),
    }


def task_phases(d: dict) -> dict:
    """Detect grasp / lift / place phases from the recorded signals."""
    grip = d["joint_pos"][:, 7]
    cube = d["cube_pos"]
    z0 = cube[0, 2]
    closed = np.where(grip < 0.02)[0]
    out = {}
    if len(closed):
        g0, g1 = int(closed[0]), int(closed[-1])
        out["grasp_start"] = g0
        out["release"] = g1
        lift = np.where(cube[:, 2] > z0 + 0.15)[0]
        out["lift_done"] = int(lift[0]) if len(lift) else None
    return out


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_dataset_overview(demos, ep, eef_speed_hist, path):
    _ = demos
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    names = list(ep["lengths"].keys())
    lengths = [ep["lengths"][n] for n in names]
    idx = np.arange(len(names))
    axes[0].bar(idx, lengths, color=vs.BLUE, alpha=0.85, width=0.7)
    axes[0].axhline(ep["mean_len"], color=vs.ORANGE, ls="--", lw=1.2,
                    label=f"mean {ep['mean_len']:.0f} samples")
    axes[0].set_xticks(idx)
    axes[0].set_xticklabels([n.replace("demo_", "") for n in names], fontsize=8)
    axes[0].set_xlabel("demonstration index")
    axes[0].set_ylabel("episode length [samples]")
    axes[0].set_title("(a) Episode lengths, 14 demonstrations")
    axes[0].legend(loc="upper left")

    axes[1].hist(eef_speed_hist, bins=60, color=vs.TEAL, alpha=0.85)
    axes[1].axvline(ep["eef_speed_mean_m_s"], color=vs.ORANGE, ls="--", lw=1.2,
                    label=f"mean {ep['eef_speed_mean_m_s']:.3f} m/s")
    axes[1].set_xlabel("end-effector speed [m/s]")
    axes[1].set_ylabel("samples")
    axes[1].set_title("(b) End-effector speed distribution")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_joint_distributions(demos, stats, path):
    q_all = np.concatenate([d["joint_pos"] for d in demos.values()], axis=0)
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 4.9))
    for i, ax in enumerate(axes.ravel()[:N_JOINTS]):
        s = stats["per_joint"][i]
        ax.hist(q_all[:, i], bins=50, color=vs.JOINT_COLORS[i], alpha=0.85)
        ax.axvline(s["limit_lo_rad"], color=vs.RED, lw=1.0, ls=":")
        ax.axvline(s["limit_hi_rad"], color=vs.RED, lw=1.0, ls=":",
                   label="joint limits")
        ax.set_title(f"q{i + 1}: {s['min_rad']:.2f} .. {s['max_rad']:.2f} rad")
        ax.set_xlabel("angle [rad]")
        ax.set_ylabel("samples")
        ax.set_xlim(s["limit_lo_rad"] * 1.05, s["limit_hi_rad"] * 1.05)
    ax = axes.ravel()[7]
    grip = q_all[:, 7]
    ax.hist(grip, bins=60, color=vs.GREY, alpha=0.9)
    ax.set_title(f"gripper width: {grip.min():.3f} .. {grip.max():.3f} m")
    ax.set_xlabel("finger opening [m]")
    ax.set_ylabel("samples")
    axes.ravel()[0].legend(loc="upper right", fontsize=7)
    fig.suptitle("Joint-angle distributions over all 3,814 samples (red dotted: mechanical limits)",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_joint_trajectories(demos, name, path):
    d = demos[name]
    q = d["joint_pos"]
    t = np.arange(len(q)) * DT
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 6.0), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1.1]})
    for i in range(N_JOINTS):
        axes[0].plot(t, q[:, i], color=vs.JOINT_COLORS[i], lw=1.6, label=f"q{i + 1}")
    axes[0].set_ylabel("joint angle [rad]")
    axes[0].set_title(f"Joint trajectories, {name} ({len(q)} samples, {t[-1]:.1f} s)")
    axes[0].legend(ncol=7, loc="upper center", bbox_to_anchor=(0.5, 1.16), fontsize=8)

    ph = task_phases(d)
    axes[1].plot(t, q[:, 7], color=vs.GREY, lw=1.8, label="gripper opening")
    axes[1].set_ylabel("opening [m]")
    axes[1].set_xlabel("time [s]")
    if "grasp_start" in ph:
        axes[1].axvspan(t[ph["grasp_start"]], t[ph["release"]], color=vs.TEAL, alpha=0.18,
                        label="gripper closed")
        axes[0].axvspan(t[ph["grasp_start"]], t[ph["release"]], color=vs.TEAL, alpha=0.10)
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_task_phases(demos, name, path):
    d = demos[name]
    t = np.arange(len(d["joint_pos"])) * DT
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 6.4), sharex=True)
    ph = task_phases(d)
    axes[0].plot(t, d["joint_pos"][:, 7], color=vs.GREY, lw=1.8)
    axes[0].set_ylabel("gripper opening [m]")
    axes[0].set_title(f"Task phases in {name}: grasp, lift and place")
    z_rest = d["cube_pos"][5, 2]
    axes[1].plot(t, (d["cube_pos"][:, 2] - z_rest) * 100, color=vs.ORANGE, lw=1.8,
                 label="cube height above rest")
    axes[1].plot(t, (d["box_pos"][:, 2] - z_rest) * 100, color=vs.PURPLE, lw=1.4, ls="--",
                 label="box root height")
    axes[1].axhline(0, color=vs.GREY, lw=0.9, ls=":")
    axes[1].set_ylabel("height [cm]")
    axes[1].legend(loc="upper left")
    dist = np.linalg.norm(d["eef_pos"] - d["cube_pos"], axis=1)
    axes[2].plot(t, dist, color=vs.BLUE, lw=1.8)
    axes[2].set_ylabel("|p$_{ee}$ - p$_{cube}$| [m]")
    axes[2].set_xlabel("time [s]")
    for ax in axes:
        if "grasp_start" in ph:
            ax.axvline(t[ph["grasp_start"]], color=vs.TEAL, lw=1.0, ls="--")
            ax.axvline(t[ph["release"]], color=vs.RED, lw=1.0, ls="--")
    if "grasp_start" in ph:
        axes[0].annotate("gripper closes", (t[ph["grasp_start"]], d["joint_pos"][ph["grasp_start"], 7]),
                         xytext=(8, 18), textcoords="offset points", fontsize=8, color=vs.TEAL,
                         arrowprops=dict(arrowstyle="->", color=vs.TEAL, lw=0.9))
        axes[0].annotate("released", (t[ph["release"]], d["joint_pos"][ph["release"], 7]),
                         xytext=(-55, 18), textcoords="offset points", fontsize=8, color=vs.RED,
                         arrowprops=dict(arrowstyle="->", color=vs.RED, lw=0.9))
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_fk_validation(name, d, pos_err_demo, rot_err_demo, val, pos_err_all, rot_err_all, path):
    _ = d, rot_err_demo, rot_err_all
    t = np.arange(len(pos_err_demo)) * DT
    fig = plt.figure(figsize=(9.8, 5.8))
    gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.30)

    ax = fig.add_subplot(gs[0, 0])
    for k, (lbl, c) in enumerate(zip(["x", "y", "z"], [vs.BLUE, vs.TEAL, vs.ORANGE])):
        ax.plot(t, pos_err_demo[:, k] * 1e6, color=c, lw=1.3, label=lbl)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("error [$\\mu$m]")
    ax.set_title(f"(a) Per-axis FK error, {name}")
    ax.legend(ncol=3)

    ax = fig.add_subplot(gs[0, 1])
    n_all = np.linalg.norm(pos_err_all, axis=1) * 1e6
    ax.hist(n_all, bins=60, color=vs.PURPLE, alpha=0.9)
    ax.set_xlabel("|FK error| [$\\mu$m]")
    ax.set_ylabel("samples")
    ax.set_title(f"(b) All 3,814 samples: mean {val['mean_pos_err_mm']*1e3:.2f} $\\mu$m, "
                 f"max {val['max_pos_err_mm']*1e3:.2f} $\\mu$m")

    ax = fig.add_subplot(gs[1, 0])
    labels = ["full model\n(DH + hand + TCP)", "flange only\n(tool offset dropped)"]
    means = [max(val["mean_pos_err_mm"], 1e-6), val["flange_only_mean_pos_err_mm"]]
    maxs = [max(val["max_pos_err_mm"], 1e-6), val["flange_only_max_pos_err_mm"]]
    x = np.arange(2)
    ax.bar(x - 0.18, means, width=0.34, color=vs.TEAL, label="mean")
    ax.bar(x + 0.18, maxs, width=0.34, color=vs.ORANGE, label="max")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("position error [mm]")
    ax.set_title("(c) Sensitivity to the tool frame")
    ax.legend(loc="upper left")
    for xi, m in zip(x, means):
        ax.text(xi - 0.18, m, f"{m:.3g}", ha="center", va="bottom", fontsize=8)

    ax = fig.add_subplot(gs[1, 1])
    omeans = [max(val["mean_rot_err_deg"], 1e-9), val["no_yaw_mean_rot_err_deg"]]
    ax.bar([0, 1], omeans, width=0.5, color=[vs.TEAL, vs.RED])
    ax.set_yscale("log")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["full model", "hand yaw (-45$\\degree$) dropped"], fontsize=8)
    ax.set_ylabel("orientation error [deg]")
    ax.set_title("(d) Sensitivity to the hand mounting rotation")
    for xi, m in zip([0, 1], omeans):
        ax.text(xi, m, f"{m:.3g}", ha="center", va="bottom", fontsize=8)
    fig.savefig(path)
    plt.close(fig)


def fig_ee_trajectory(demos, name, path):
    from matplotlib.lines import Line2D
    d = demos[name]
    p = d["eef_pos"]
    fig = plt.figure(figsize=(10.6, 5.0))
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    ax.set_proj_type("ortho")
    ax.plot(p[:, 0], p[:, 1], p[:, 2], color=vs.BLUE, lw=2.0, zorder=6)
    vs.draw_box(ax, d["cube_pos"][0], 0.02, 0.02, 0.02, vs.ORANGE, lw=1.2, zorder=5)
    vs.draw_box(ax, d["box_pos"][0], 0.10, 0.10, 0.11, vs.PURPLE, lw=1.2, alpha=0.85, zorder=5)
    ax.scatter([p[0, 0]], [p[0, 1]], [p[0, 2]], color=vs.GREEN, s=40, depthshade=False, zorder=8)
    ax.scatter([p[-1, 0]], [p[-1, 1]], [p[-1, 2]], color=vs.RED, s=40, depthshade=False, zorder=8)
    pts = np.vstack([p, d["cube_pos"][0][None], d["box_pos"][0][None]])
    lo, hi = pts.min(0), pts.max(0)
    ax.set_xlim(lo[0] - 0.04, hi[0] + 0.04)
    ax.set_ylim(lo[1] - 0.04, hi[1] + 0.04)
    ax.set_zlim(0.0, hi[2] + 0.05)
    ax.set_box_aspect((1, 1, 0.95), zoom=0.92)
    ax.view_init(elev=20, azim=-55)
    ax.set_xlabel("x [m]", labelpad=6)
    ax.set_ylabel("y [m]", labelpad=14)
    ax.set_zlabel("z [m]", labelpad=4)
    ax.tick_params(labelsize=7, pad=0)
    ax.grid(True, alpha=0.45)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_facecolor((1, 1, 1, 1))
        pane.pane.set_edgecolor("#dddddd")
    ax.set_title("(a) 3D end-effector trajectory", fontsize=10)
    handles = [
        Line2D([0], [0], color=vs.BLUE, lw=2.0, label="end-effector path"),
        Line2D([0], [0], color=vs.ORANGE, lw=1.4, label="cube (4 cm)"),
        Line2D([0], [0], color=vs.PURPLE, lw=1.4, label="box (20 x 20 x 22 cm)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=vs.GREEN, ms=6, label="start"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=vs.RED, ms=6, label="end"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=7, frameon=False)

    ax = fig.add_subplot(1, 2, 2)
    ax.plot(p[:, 0], p[:, 1], color=vs.BLUE, lw=1.6)
    sc = ax.scatter(p[:, 0], p[:, 1], c=np.arange(len(p)) * DT, cmap="viridis", s=6)
    ax.add_patch(plt.Rectangle((d["box_pos"][0, 0] - 0.10, d["box_pos"][0, 1] - 0.10), 0.20, 0.20,
                               fill=False, edgecolor=vs.PURPLE, lw=1.2))
    ax.add_patch(plt.Rectangle((d["cube_pos"][0, 0] - 0.02, d["cube_pos"][0, 1] - 0.02), 0.04, 0.04,
                               fill=False, edgecolor=vs.ORANGE, lw=1.2))
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("time [s]")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.set_title("(b) Top view, with the box footprint", fontsize=10)
    handles = [Line2D([0], [0], color=vs.ORANGE, lw=1.4, label="cube"),
               Line2D([0], [0], color=vs.PURPLE, lw=1.4, label="box")]
    ax.legend(handles=handles, loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_workspace(demos, path):
    fig = plt.figure(figsize=(10.6, 5.0))
    ax: Axes3D = fig.add_subplot(1, 2, 1, projection="3d")
    ax.set_proj_type("ortho")
    cmap = plt.get_cmap("turbo")
    allp = []
    for k, (name, d) in enumerate(demos.items()):
        _ = name
        p = d["eef_pos"]
        allp.append(p)
        ax.scatter(p[::3, 0], p[::3, 1], p[::3, 2], s=3,
                   color=cmap(k / max(1, len(demos) - 1)), alpha=0.75, depthshade=False)
    allp = np.vstack(allp)
    lo, hi = allp.min(0), allp.max(0)
    pad = 0.03
    ax.set_xlim(lo[0] - pad, hi[0] + pad)
    ax.set_ylim(lo[1] - pad, hi[1] + pad)
    ax.set_zlim(0.0, hi[2] + pad)
    ax.set_box_aspect((1, 1, 0.95), zoom=0.92)
    ax.view_init(elev=20, azim=-55)
    ax.set_xlabel("x [m]", labelpad=6)
    ax.set_ylabel("y [m]", labelpad=14)
    ax.set_zlabel("z [m]", labelpad=4)
    ax.tick_params(labelsize=7, pad=0)
    ax.grid(True, alpha=0.45)
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.pane.set_facecolor((1, 1, 1, 1))
        pane.pane.set_edgecolor("#dddddd")
    ax.set_title("(a) End-effector points, 14 demonstrations", fontsize=10)

    ax = fig.add_subplot(1, 2, 2)
    for k, (name, d) in enumerate(demos.items()):
        _ = name
        p = d["eef_pos"]
        ax.scatter(p[::3, 0], p[::3, 1], s=3, color=cmap(k / max(1, len(demos) - 1)), alpha=0.75)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_aspect("equal")
    ax.set_title("(b) Top view of the workspace", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_arm_configs(demos, name, path):
    d = demos[name]
    ph = task_phases(d)
    n = len(d["joint_pos"])
    idxs = [0, ph.get("grasp_start", n // 3), ph.get("lift_done", n // 2) or n // 2, n - 1]
    titles = ["(a) initial pose", "(b) grasping the cube", "(c) carrying (lifted)", "(d) releasing in the box"]
    fig = plt.figure(figsize=(10.4, 7.6))
    for k, (i, title) in enumerate(zip(idxs, titles)):
        ax = fig.add_subplot(2, 2, k + 1, projection="3d")
        ax.computed_zorder = False
        vs.draw_table(ax)
        for coll in ax.collections:
            coll.set_zorder(0)
        q = d["joint_pos"][i]
        vs.draw_arm(ax, q[:7], width=q[7])
        vs.draw_box(ax, d["cube_pos"][i], 0.02, 0.02, 0.02, vs.ORANGE, lw=1.3)
        vs.draw_box(ax, d["box_pos"][i], 0.10, 0.10, 0.11, vs.PURPLE, lw=1.3, alpha=0.85)
        ax.scatter(*d["eef_pos"][i], color=vs.ACCENT, s=25)
        vs.style_3d_axes(ax, labels=(k % 2 == 0))
        ax.set_title(f"{title}  (t = {i * DT:.2f} s)")
        if k == 0:
            from matplotlib.lines import Line2D
            handles = [Line2D([0], [0], color=vs.ORANGE, lw=1.4, label="cube (4 cm)"),
                       Line2D([0], [0], color=vs.PURPLE, lw=1.4, label="box (20 x 20 x 22 cm)"),
                       Line2D([0], [0], marker="o", color="w", markerfacecolor=vs.ACCENT, ms=6,
                              label="tool centre")]
            ax.legend(handles=handles, loc="upper right", fontsize=7.5, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_manipulability(demos, name, path):
    d = demos[name]
    q = d["joint_pos"][:, :7]
    w = np.array([manipulability(qi) for qi in q])
    cond = np.array([condition_number(qi) for qi in q])
    t = np.arange(len(q)) * DT
    fig, axes = plt.subplots(2, 1, figsize=(9.2, 5.0), sharex=True)
    axes[0].plot(t, w, color=vs.TEAL, lw=1.8)
    axes[0].set_ylabel("Yoshikawa index $\\sqrt{\\det(JJ^T)}$")
    axes[0].set_title(f"Dexterity along the trajectory, {name}")
    axes[1].plot(t, cond, color=vs.PURPLE, lw=1.8)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("condition number $\\sigma_1/\\sigma_7$")
    axes[1].set_xlabel("time [s]")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fig_camera_frames(name, path, idxs=(0, 200, 420)):
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 6.4))
    for j, i in enumerate(idxs):
        tab = camera_frame(DATA, name, i, "table_cam")
        wri = camera_frame(DATA, name, i, "wrist_cam")
        axes[0, j].imshow(tab)
        axes[0, j].set_title(f"overhead camera, t = {i * DT:.1f} s", fontsize=9)
        axes[1, j].imshow(wri)
        axes[1, j].set_title("wrist camera", fontsize=9)
        for ax in (axes[0, j], axes[1, j]):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
    fig.suptitle("Recorded camera observations in the dataset (shown for context, not used by the kinematics)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    os.makedirs(FIG, exist_ok=True)
    os.makedirs(RES, exist_ok=True)
    vs.apply_style()

    demos = load_demos()
    print(f"loaded {len(demos)} demonstrations")

    ep = episode_summary(demos)
    stats = joint_stats(demos)
    val, pos_err, rot_err = validate_fk(demos)
    for k, m in val["methods"].items():
        print("FK %-10s mean %.2e mm, max %.2e mm, mean rot %.2e deg" % (
            k, m["mean_pos_err_mm"], m["max_pos_err_mm"], m["mean_rot_err_deg"]))

    eef_speed = np.concatenate([
        np.linalg.norm(np.diff(d["eef_pos"], axis=0), axis=1) / DT for d in demos.values()
    ])

    # per-demo FK error split for the figure
    name = "demo_0"
    d = demos[name]
    q = d["joint_pos"][:, :7]
    pe = np.array([fk(qi)[:3, 3] - p for qi, p in zip(q, d["eef_pos"])])
    re = np.array([np.linalg.norm(rotvec(quat_wxyz_to_matrix(qu) @ fk(qi)[:3, :3].T))
                   for qi, qu in zip(q, d["eef_quat"])])

    fig_dataset_overview(demos, ep, eef_speed, os.path.join(FIG, "fig01_dataset_overview.png"))
    fig_joint_distributions(demos, stats, os.path.join(FIG, "fig02_joint_distributions.png"))
    fig_joint_trajectories(demos, name, os.path.join(FIG, "fig03_joint_trajectories.png"))
    fig_task_phases(demos, name, os.path.join(FIG, "fig04_task_phases.png"))
    fig_fk_validation(name, d, pe, re, val, pos_err, rot_err,
                      os.path.join(FIG, "fig05_fk_validation.png"))
    fig_ee_trajectory(demos, name, os.path.join(FIG, "fig06_ee_trajectory.png"))
    fig_workspace(demos, os.path.join(FIG, "fig07_workspace.png"))
    fig_arm_configs(demos, name, os.path.join(FIG, "fig08_arm_configs.png"))
    fig_manipulability(demos, name, os.path.join(FIG, "fig09_dexterity.png"))
    fig_camera_frames(name, os.path.join(FIG, "fig10_camera_frames.png"))

    phases = {k: task_phases(v) for k, v in demos.items()}
    with open(os.path.join(RES, "dataset_summary.json"), "w") as f:
        json.dump({"episode": ep, "joints": stats, "phases": phases}, f, indent=2)
    with open(os.path.join(RES, "fk_validation.json"), "w") as f:
        json.dump(val, f, indent=2)

    # CSV of joint statistics
    import csv
    with open(os.path.join(RES, "joint_stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats["per_joint"][0].keys()))
        w.writeheader()
        w.writerows(stats["per_joint"])

    print("figures written to", FIG)
    print(json.dumps({k: v for k, v in val.items() if k != "per_demo"}, indent=2))


if __name__ == "__main__":
    main()
