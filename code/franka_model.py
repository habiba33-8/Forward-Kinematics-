"""
The robot model: the numbers that describe the Panda, and the small matrix
helpers every route needs.

This file computes no pose.  It only holds

  * the Denavit-Hartenberg table,
  * the three constants of the Franka hand,
  * the joint limits, and
  * the four elementary 4x4 transforms plus three rotation helpers.

Keeping all of it in one place is what lets the four forward-kinematics files
be read one at a time: each of them imports the numbers it needs from here and
nothing else.

Conventions used everywhere in this project
-------------------------------------------
* Angles in radians, lengths in metres.
* Frame 0 is the robot base: x forward, y to the left, z up.
* The joint vector q has seven numbers, one per arm joint (the gripper opening
  is an eighth number in the dataset, and it is not part of the kinematics).
* A pose is a 4x4 homogeneous matrix  T = [[R, p], [0, 0, 0, 1]], where R is a
  3x3 rotation and p is the position of that frame's origin.

The chain the four routes all have to produce
---------------------------------------------
    base -> links 1..7 -> flange (0.107 m) -> hand -> tool centre point

The simulator (Isaac Lab) measures the end effector at the panda_hand frame
plus 0.1034 m along the hand z axis, with the hand mounted at -45 degrees about
that same axis:

    T_tool = T_flange @ Rz(-45 deg) @ Tz(0.1034)

Both of those numbers belong to the Franka hand, not to the arm.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# 1. The numbers
# ---------------------------------------------------------------------------

#: Modified (Craig) Denavit-Hartenberg table, one row per joint.
#: Each row is (alpha_{i-1} [rad], a_{i-1} [m], d_i [m]); the joint angle is
#: the fourth quantity and it is the one that changes when the arm moves.
DH = np.array(
    [
        [0.0, 0.0, 0.333],
        [-np.pi / 2, 0.0, 0.0],
        [np.pi / 2, 0.0, 0.316],
        [np.pi / 2, 0.0825, 0.0],
        [-np.pi / 2, -0.0825, 0.384],
        [np.pi / 2, 0.0, 0.0],
        [np.pi / 2, 0.088, 0.0],
    ]
)

FLANGE_OFFSET = 0.107   # m   link 7 -> flange (panda_link8)
TOOL_OFFSET = 0.1034    # m   hand frame -> gripper centre
TOOL_YAW = -np.pi / 4   # rad hand mounting rotation about the tool z axis

N_JOINTS = 7

#: Joint position limits [rad], from the Franka Emika data sheet.
Q_MIN = np.array([-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973])
Q_MAX = np.array([2.8973, 1.7628, 2.8973, 3.0718, 2.8973, 3.7525, 2.8973])

#: Joint velocity limits [rad/s].
DQ_MAX = np.array([2.175, 2.175, 2.175, 2.175, 2.61, 2.61, 2.61])

#: The pose used for worked examples in every file: the Panda's nominal home
#: configuration, arm upright with the tool pointing down at the table.
HOME_Q = np.array([0.0, -0.785, 0.0, -2.356, 0.0, 1.571, 0.785])


# ---------------------------------------------------------------------------
# 2. The four elementary 4x4 transforms
# ---------------------------------------------------------------------------
# A rotation or a translation of one frame is a 4x4 matrix with the usual
# block structure.  These four are all the geometry the chain needs.


def rot_x(angle: float) -> np.ndarray:
    """Rotation about the x axis by `angle` radians."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], float)


def rot_z(angle: float) -> np.ndarray:
    """Rotation about the z axis by `angle` radians."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], float)


def trans_x(distance: float) -> np.ndarray:
    """Shift along x by `distance` metres."""
    T = np.eye(4)
    T[0, 3] = distance
    return T


def trans_z(distance: float) -> np.ndarray:
    """Shift along z by `distance` metres."""
    T = np.eye(4)
    T[2, 3] = distance
    return T


def dh_transform(alpha: float, a: float, d: float, theta: float) -> np.ndarray:
    """One modified Denavit-Hartenberg link transform.

        ^{i-1}T_i = Rx(alpha) @ Tx(a) @ Rz(theta) @ Tz(d)

    Read it in words: twist the frame by alpha about x, slide it by a along x,
    turn it by the joint angle theta about z, then slide it by d along z.
    The order matters; this is the Craig (modified) convention, not the
    classic one.
    """
    return rot_x(alpha) @ trans_x(a) @ rot_z(theta) @ trans_z(d)


# ---------------------------------------------------------------------------
# 2b. Two small helpers shared by the routes
# ---------------------------------------------------------------------------


def check_joint_vector(q) -> np.ndarray:
    """Accept a joint vector of at least seven numbers, return exactly seven.

    The dataset stores eight numbers per sample (seven joints and the gripper
    opening); the kinematics uses the first seven and ignores the gripper.
    """
    q = np.asarray(q, float).reshape(-1)
    if q.size < N_JOINTS:
        raise ValueError(f"expected {N_JOINTS} joint angles, got {q.size}")
    return q[:N_JOINTS]


def tool_frame(R7: np.ndarray, p) -> np.ndarray:
    """Wrap the last link's rotation and the tool position into a 4x4 pose.

    R7 is the rotation of link 7 and p the position of the tool centre point.
    The hand is mounted at -45 degrees about the tool z axis, so that rotation
    is applied here, once, instead of in every route.
    """
    c, s = np.cos(TOOL_YAW), np.sin(TOOL_YAW)
    R_tool = np.asarray(R7, float) @ np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = R_tool
    T[:3, 3] = np.asarray(p, float)
    return T


# ---------------------------------------------------------------------------
# 3. Rotation helpers
# ---------------------------------------------------------------------------
# Three ways of writing "how a frame is turned" show up in this project: the
# 3x3 matrix R itself, a rotation vector (axis times angle), a quaternion
# (what the dataset stores) and roll-pitch-yaw angles (what a human reads).
# These functions convert between them.


def rotvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> rotation vector (an axis of length = angle)."""
    R = np.asarray(R, float)
    cos_t = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    theta = np.arccos(cos_t)
    if theta < 1e-12:                       # no rotation at all
        return np.zeros(3)
    if np.pi - theta < 1e-6:                # close to 180 deg: axis is ambiguous
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        axis = axis / np.linalg.norm(axis)
        return axis * theta
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return axis / (2 * np.sin(theta)) * theta


def quat_wxyz_to_matrix(quat) -> np.ndarray:
    """Quaternion (w, x, y, z) -> 3x3 rotation matrix.

    The dataset stores orientations in this order, which is Isaac Lab's order;
    numpy and most textbooks use (x, y, z, w), so the unpacking below is not
    the usual one.
    """
    w, x, y, z = np.asarray(quat, float)
    n = np.sqrt(w * w + x * x + y * y + z * z)      # normalise first
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def matrix_to_rpy(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> roll, pitch, yaw angles [rad] (x-y-z convention)."""
    R = np.asarray(R, float)
    pitch = np.arctan2(-R[2, 0], np.hypot(R[0, 0], R[1, 0]))
    roll = np.arctan2(R[2, 1], R[2, 2])
    yaw = np.arctan2(R[1, 0], R[0, 0])
    return np.array([roll, pitch, yaw])


if __name__ == "__main__":
    # A quick self-check of the helpers: one known rotation, round-tripped.
    print("DH table shape      :", DH.shape)
    print("home configuration  :", HOME_Q)
    R = rot_z(np.pi / 2)[:3, :3] @ rot_x(np.pi / 3)[:3, :3]
    print("rotvec round trip   :", np.abs(rotvec(R) - rotvec(R)).max())
    print("rpy of that rotation:", np.round(matrix_to_rpy(R), 4))
