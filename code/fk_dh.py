"""
Route 1 - forward kinematics by the Denavit-Hartenberg matrix chain.

This is the textbook route.  Every joint gets one 4x4 matrix built from four
numbers (two twists, two lengths, one angle), and the seven matrices are
multiplied in order:

    T_tool = T_base^1 @ T_1^2 @ ... @ T_6^7 @ T_flange @ T_tool

The product is the pose of the tool: a rotation and a position in one matrix.
Everything else in this project is checked against this route.

What the seven matrices are
---------------------------
Each one is  ^{i-1}T_i = Rx(alpha) Tx(a) Rz(theta) Tz(d), the modified Craig
transform from franka_model.dh_transform.  Only theta changes when the arm
moves; alpha, a and d are fixed by the robot's geometry (Table 2 of the
report).

The chain has two extra transforms after the seventh joint
---------------------------------------------------------
    flange : Tz(0.107)                        link 7 -> panda_link8
    tool   : Rz(-45 deg) @ Tz(0.1034)         the hand, and the gripper centre

Run this file on its own to print the worked example of the report:

    python3 fk_dh.py
"""

from __future__ import annotations

import numpy as np

from franka_model import (
    DH,
    FLANGE_OFFSET,
    HOME_Q,
    N_JOINTS,
    TOOL_OFFSET,
    TOOL_YAW,
    dh_transform,
    rot_z,
    trans_z,
)


def fk_frames(q) -> list[np.ndarray]:
    """The ten frames of the chain, base to tool.

    The list is ordered along the arm:

        index 0     base
        index 1..7  the frame at the end of link 1 ... link 7
        index 8     flange (link 7 shifted 0.107 m along its z axis)
        index 9     tool centre point (flange turned -45 deg, shifted 0.1034 m)

    Keeping every frame, not only the last one, is what makes the Jacobian in
    fk_jacobian.py possible: it needs the joint axes, and those are the z axes
    of frames 1..7.
    """
    q = np.asarray(q, float).reshape(-1)
    if q.size < N_JOINTS:
        raise ValueError(f"expected {N_JOINTS} joint angles, got {q.size}")

    frames = [np.eye(4)]        # frame 0: the base
    T = np.eye(4)               # running product
    for i in range(N_JOINTS):
        alpha, a, d = DH[i]                       # three fixed numbers
        theta = q[i]                              # the one that moves
        T = T @ dh_transform(alpha, a, d, theta)  # multiply on the right
        frames.append(T.copy())

    T_flange = T @ trans_z(FLANGE_OFFSET)                     # link 7 -> flange
    frames.append(T_flange)

    T_tool = T_flange @ rot_z(TOOL_YAW) @ trans_z(TOOL_OFFSET)  # hand -> gripper centre
    frames.append(T_tool)
    return frames


def fk(q) -> np.ndarray:
    """Pose of the tool centre point (4x4) for the joint vector q."""
    return fk_frames(q)[-1]


def fk_position(q) -> np.ndarray:
    """Position of the tool centre point only (3 numbers, in metres)."""
    return fk(q)[:3, 3]


def link_points(q) -> np.ndarray:
    """The ten chain points as (10, 3) positions - what the figures draw.

    Row 0 is the base, rows 1..7 are the joints, row 8 the flange and row 9
    the tool centre point.  The drawing code joins consecutive rows with a
    line, so this is the whole arm skeleton.
    """
    return np.array([T[:3, 3] for T in fk_frames(q)])


if __name__ == "__main__":
    # The worked example from Section 4.3 of the report: the home
    # configuration, multiplied out by hand.
    T = fk(HOME_Q)
    print("home configuration q =", np.round(HOME_Q, 3))
    print("tool pose T_tool =")
    print(np.round(T, 4))
    print("tool position [m]   :", np.round(T[:3, 3], 4))
    print("tool z axis [m]     :", np.round(T[:3, 2], 4), "(points down: the hand is upside down)")

    # The same pose reached by the other two closed-form routes, as a check.
    from fk_geometric import fk_geometric
    from fk_algebraic import fk_algebraic

    print("difference from geometric route:", f"{np.abs(T - fk_geometric(HOME_Q)).max():.2e}")
    print("difference from algebraic route:", f"{np.abs(T - fk_algebraic(HOME_Q)).max():.2e}")
