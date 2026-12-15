"""
Experiments for the forward-kinematics project.

Four things are measured here, one per route and one for the whole set:

1. agreement between the three closed-form routes (DH, geometric, algebraic),
2. cost of each route in microseconds per call,
3. the Jacobian against finite differences and against the recorded motion,
4. a path rebuilt by integrating the Jacobian, compared with the recorded one.

Writes results/fk_experiments.json and three figures.

Run:  python3 fk_experiments.py
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import matplotlib.pyplot as plt

import viz_style as vs
from dataset_analysis import DT, RES, FIG, load_demos
from franka_model import N_JOINTS, Q_MAX, Q_MIN, rotvec
from fk_dh import fk
from fk_jacobian import jacobian, jacobian_numeric, fk_by_integration
from fk_geometric import fk_geometric
from fk_algebraic import fk_algebraic

ROUTES = {"DH chain": fk, "geometric": fk_geometric, "algebraic": fk_algebraic}


# ---------------------------------------------------------------------------
# 1. Do the three routes give the same pose?
# ---------------------------------------------------------------------------
def route_agreement(demos: dict, n_random: int = 20000) -> dict:
    rng = np.random.default_rng(7)
    qs = [d["joint_pos"][:, :N_JOINTS] for d in demos.values()]
    qs.append(rng.uniform(Q_MIN * 0.95, Q_MAX * 0.95, size=(n_random, N_JOINTS)))
    q_all = np.vstack(qs)

    pairs = [("geometric", "algebraic"), ("DH chain", "geometric"), ("DH chain", "algebraic")]
    out = {"n_poses": int(len(q_all)), "pairs": {}}
    T_ref = None
    for i, q in enumerate(q_all):
        T = fk(q)
        if i == 0:
            T_ref = T
        for a, b in pairs:
            d = np.abs(ROUTES[a](q) - ROUTES[b](q)).max()
            out["pairs"].setdefault(f"{a} vs {b}", []).append(d)
    for k, v in out["pairs"].items():
        v = np.array(v)
        out["pairs"][k] = {
            "max_abs_diff": float(v.max()),
            "mean_abs_diff": float(v.mean()),
        }
    out["note"] = ("largest absolute difference over the 4x4 pose matrices, "
                   "positions in metres and rotation entries dimensionless")
    return out


# ---------------------------------------------------------------------------
# 2. Cost of one call
# ---------------------------------------------------------------------------
def route_timing(n: int = 20000) -> dict:
    rng = np.random.default_rng(3)
    qs = rng.uniform(Q_MIN * 0.9, Q_MAX * 0.9, size=(n, N_JOINTS))
    out = {}
    for name, route in ROUTES.items():
        route(qs[0])                                  # warm up
        t0 = time.perf_counter()
        for q in qs:
            route(q)
        dt = (time.perf_counter() - t0) / n
        out[name] = {"microseconds_per_call": float(dt * 1e6)}
    return out


# ---------------------------------------------------------------------------
# 3. Jacobian against finite differences and against the recorded motion
# ---------------------------------------------------------------------------
def jacobian_checks(demos: dict, n_random: int = 500) -> dict:
    rng = np.random.default_rng(11)
    qs = rng.uniform(Q_MIN * 0.9, Q_MAX * 0.9, size=(n_random, N_JOINTS))
    worst = 0.0
    rel = []
    for q in qs:
        Ja, Jn = jacobian(q), jacobian_numeric(q)
        worst = max(worst, np.abs(Ja - Jn).max())
        rel.append(np.linalg.norm(Ja - Jn) / np.linalg.norm(Ja))

    # recorded motion: joint rates in, tool velocity out.
    # Both rates are central differences of the recorded joint angles and of
    # the recorded tool positions, so the two sides of the comparison come from
    # the same record and only the discretisation error is left.
    per_demo = {}
    all_err = []
    logged_diff = []
    for name, d in demos.items():
        q = d["joint_pos"][:, :N_JOINTS]
        qd = (q[2:] - q[:-2]) / (2 * DT)
        logged_diff.append(d["joint_vel"][1:-1, :N_JOINTS] - qd)
        v_rec = (d["eef_pos"][2:] - d["eef_pos"][:-2]) / (2 * DT)
        v_pred = np.array([jacobian(q[t])[:3] @ qd[t - 1] for t in range(1, len(q) - 1)])
        err = np.linalg.norm(v_pred - v_rec, axis=1)
        speed = np.linalg.norm(v_rec, axis=1)
        per_demo[name] = {
            "rms_velocity_err_mm_s": float(np.sqrt((err ** 2).mean()) * 1e3),
            "max_velocity_err_mm_s": float(err.max() * 1e3),
            "mean_speed_mm_s": float(speed.mean() * 1e3),
        }
        all_err.append(err)
    e = np.concatenate(all_err)
    return {
        "n_random_configurations": n_random,
        "max_abs_diff_vs_finite_difference": float(worst),
        "mean_relative_diff": float(np.mean(rel)),
        "velocity_rms_err_mm_s": float(np.sqrt((e ** 2).mean()) * 1e3),
        "velocity_max_err_mm_s": float(e.max() * 1e3),
        "logged_joint_vel_rms_diff_rad_s": float(
            np.sqrt((np.concatenate(logged_diff) ** 2).mean())),
        "per_demo": per_demo,
    }


# ---------------------------------------------------------------------------
# 4. Path rebuilt by integrating the Jacobian
# ---------------------------------------------------------------------------
def integration_test(demos: dict) -> dict:
    per_demo = {}
    paths = {}
    for name, d in demos.items():
        q = d["joint_pos"][:, :N_JOINTS]
        p_int = fk_by_integration(q, DT, q_start=d["eef_pos"][0])
        err = np.linalg.norm(p_int - d["eef_pos"], axis=1)
        paths[name] = (p_int, d["eef_pos"])
        per_demo[name] = {
            "samples": int(len(q)),
            "final_drift_mm": float(err[-1] * 1e3),
            "max_err_mm": float(err.max() * 1e3),
            "rms_err_mm": float(np.sqrt((err ** 2).mean()) * 1e3),
            "path_length_m": float(np.linalg.norm(np.diff(d["eef_pos"], axis=0), axis=1).sum()),
        }
    return {"per_demo": per_demo}, paths


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_method_agreement(agr, timing, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    ax = axes[0]
    names = list(agr["pairs"])
    vals = np.array([agr["pairs"][k]["max_abs_diff"] for k in names]) * 1e16
    y = np.arange(len(names))
    ax.barh(y, vals, color=vs.ACCENT, height=0.45)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("largest difference, in units of 1e-16")
    ax.set_title("(a) The three routes agree to machine precision", fontsize=9)
    ax.set_xlim(0, max(vals.max() * 1.35, 1.0))
    for yi, v in zip(y, vals):
        ax.text(v + vals.max() * 0.03, yi, f"{v:.1f}e-16", va="center", fontsize=8)

    ax = axes[1]
    labels = ["DH chain", "geometric", "algebraic"]
    us = [timing[k]["microseconds_per_call"] for k in labels]
    ax.bar(labels, us, color=[vs.ACCENT, vs.ACCENT2, vs.ACCENT3], width=0.55)
    ax.set_ylabel("microseconds per call")
    ax.set_title("(b) Cost of one forward-kinematics call", fontsize=9)
    ax.tick_params(axis="x", labelsize=9)
    for i, v in enumerate(us):
        ax.text(i, v * 1.02, f"{v:.0f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_jacobian_check(jac, demos, path):
    d = demos["demo_0"]
    q = d["joint_pos"][:, :N_JOINTS]
    qd = (q[2:] - q[:-2]) / (2 * DT)
    v_rec = (d["eef_pos"][2:] - d["eef_pos"][:-2]) / (2 * DT)
    v_pred = np.array([jacobian(q[t])[:3] @ qd[t - 1] for t in range(1, len(q) - 1)])
    t = np.arange(1, len(q) - 1) * DT

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.2))
    ax = axes[0]
    ax.plot(t, np.linalg.norm(v_rec, axis=1) * 1e3, color=vs.ACCENT, lw=1.4,
            label="recorded")
    ax.plot(t, np.linalg.norm(v_pred, axis=1) * 1e3, color=vs.ACCENT2, lw=1.2,
            ls="--", label="J(q) q_dot")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("tool speed [mm/s]")
    ax.set_title("(a) Tool speed, demo_0", fontsize=9)
    ax.legend(fontsize=8, frameon=False)

    ax = axes[1]
    err = np.linalg.norm(v_pred - v_rec, axis=1) * 1e3
    ax.plot(t, err, color=vs.ACCENT3, lw=1.2)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("velocity error [mm/s]")
    ax.set_title("(b) Difference between the two", fontsize=9)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def fig_integration(integ, paths, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3))
    ax = axes[0]
    p_int, p_rec = paths["demo_0"]
    ax.plot(p_rec[:, 0], p_rec[:, 1], color=vs.ACCENT, lw=1.6, label="recorded")
    ax.plot(p_int[:, 0], p_int[:, 1], color=vs.ACCENT2, lw=1.1, ls="--",
            label="integrated from J")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.set_title("(a) Tool path of demo_0, seen from above", fontsize=9)
    ax.legend(fontsize=8, frameon=False)
    ax.set_aspect("equal", adjustable="datalim")

    ax = axes[1]
    names = list(integ["per_demo"])
    drift = [integ["per_demo"][n]["final_drift_mm"] for n in names]
    x = np.arange(len(names))
    ax.bar(x, drift, color=vs.ACCENT3, width=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([n.replace("demo_", "d") for n in names], fontsize=7.5)
    ax.set_xlabel("demonstration")
    ax.set_ylabel("final drift [mm]")
    ax.set_title("(b) Error at the end of each path", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    os.makedirs(RES, exist_ok=True)
    vs.apply_style()
    demos = load_demos()
    print(f"loaded {len(demos)} demonstrations")

    agr = route_agreement(demos)
    print("agreement:", json.dumps({k: v["max_abs_diff"] for k, v in agr["pairs"].items()}))
    tim = route_timing()
    print("timing (us):", {k: round(v["microseconds_per_call"], 1) for k, v in tim.items()})
    jac = jacobian_checks(demos)
    print("jacobian: FD diff %.2e, velocity rms %.2f mm/s" % (
        jac["max_abs_diff_vs_finite_difference"], jac["velocity_rms_err_mm_s"]))
    integ, paths = integration_test(demos)
    print("integration: median final drift %.3f mm" % np.median(
        [v["final_drift_mm"] for v in integ["per_demo"].values()]))

    fig_method_agreement(agr, tim, os.path.join(FIG, "fig11_method_agreement.png"))
    fig_jacobian_check(jac, demos, os.path.join(FIG, "fig12_jacobian_check.png"))
    fig_integration(integ, paths, os.path.join(FIG, "fig13_velocity_integration.png"))

    with open(os.path.join(RES, "fk_experiments.json"), "w") as f:
        json.dump({"agreement": agr, "timing": tim, "jacobian": jac,
                   "integration": integ}, f, indent=2)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
