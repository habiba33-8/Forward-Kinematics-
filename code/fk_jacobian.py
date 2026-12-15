"""
Route 4 - the Jacobian: forward kinematics at the level of velocities.

Why this route exists
---------------------
The first three routes answer "where is the tool?" for one joint vector.  The
Jacobian answers "how fast is the tool moving, and in which direction?" for one
joint vector and one set of joint rates:

    v = J(q) @ q_dot

with v the six-number twist of the tool (three linear velocities, three angular
velocities) and J a 6x7 matrix.  It is the derivative of the forward kinematics
written out, and it is the route that matters in practice: every controller,
every path planner and every resolved-rate IK loop uses it.

It is also a forward-kinematics route in its own right, because a path can be
rebuilt from velocities alone.  Take the recorded joint rates, turn them into
tool velocities, and add them up over time: the result is the tool path.  If
that path lands on the recorded one, the model is right in a second, stronger
sense - not just at single poses but along a whole motion.

What a column of the Jacobian means
-----------------------------------
Joint i turns about the z axis of its own frame, through the origin of that
frame.  So column i is

    J_i = [ z_i x (p_tool - p_i) ; z_i ]

The top three numbers are the linear velocity that joint i produces at the
tool, the bottom three the angular velocity.  That is why the file needs the
frames from route 1: the z axes and origins are exactly the frames of the DH
chain.

Run this file on its own to see the checks of Section 6.3:

    python3 fk_jacobian.py
"""

from __future__ import annotations

import numpy as np

from franka_model import HOME_Q, N_JOINTS, check_joint_vector, rotvec
from fk_dh import fk, fk_frames


def jacobian(q) -> np.ndarray:
    """Geometric Jacobian (6x7) of the tool centre point, in the base frame."""
    frames = fk_frames(q)
    p_tool = frames[-1][:3, 3]           # where the tool is

    J = np.zeros((6, N_JOINTS))
    for i in range(N_JOINTS):
        T_i = frames[i + 1]              # the frame that joint i turns
        z_i = T_i[:3, 2]                 # its axis, a unit vector
        p_i = T_i[:3, 3]                 # a point on that axis
        J[:3, i] = np.cross(z_i, p_tool - p_i)   # linear part
        J[3:, i] = z_i                           # angular part
    return J


def jacobian_numeric(q, h: float = 1e-6) -> np.ndarray:
    """The same matrix by central differences - used only to check the above.

    Nudge one joint by +h and -h, measure how the tool pose changes, divide by
    2h.  If the analytic Jacobian and this one agree, the derivative was taken
    correctly.
    """
    q = np.asarray(q, float)
    J = np.zeros((6, N_JOINTS))
    for i in range(N_JOINTS):
        dq = np.zeros(N_JOINTS)
        dq[i] = h
        T_plus, T_minus = fk(q + dq), fk(q - dq)
        J[:3, i] = (T_plus[:3, 3] - T_minus[:3, 3]) / (2 * h)
        J[3:, i] = rotvec(T_plus[:3, :3] @ T_minus[:3, :3].T) / (2 * h)
    return J


def fk_jacobian_velocity(q, q_dot) -> np.ndarray:
    """Tool twist [linear; angular] for joint rates q_dot, from J(q) @ q_dot."""
    return jacobian(check_joint_vector(q)) @ np.asarray(q_dot, float)[:N_JOINTS]


def fk_by_integration(q_seq, dt: float, q_start=None) -> np.ndarray:
    """Rebuild the tool path by integrating the Jacobian along a recorded motion.

    q_seq is the recorded joint angles, one row per sample, dt the time between
    samples.  The joint rates are read off the recording by differencing, the
    Jacobian turns them into tool velocities, and the trapezoidal rule adds the
    velocities up into a path.

    The start position is the model's own position at the first sample, unless
    q_start is given, so the rebuilt path can be compared with the recorded one
    without any head start.
    """
    q_seq = np.asarray(q_seq, float)[:, :N_JOINTS]
    n = len(q_seq)
    p = np.zeros((n, 3))
    p[0] = fk(q_seq[0])[:3, 3] if q_start is None else np.asarray(q_start, float)

    for t in range(1, n):
        q_dot = (q_seq[t] - q_seq[t - 1]) / dt          # joint rates, from the data
        v0 = fk_jacobian_velocity(q_seq[t - 1], q_dot)[:3]   # velocity at the start of the step
        v1 = fk_jacobian_velocity(q_seq[t], q_dot)[:3]       # velocity at the end
        p[t] = p[t - 1] + 0.5 * (v0 + v1) * dt               # trapezoidal step
    return p


# ---------------------------------------------------------------------------
# Two numbers that describe how well the arm can move at a pose
# ---------------------------------------------------------------------------


def manipulability(q) -> float:
    """Yoshikawa manipulability, sqrt(det(J J^T)).

    Large means the tool can move easily in every direction; zero means the
    arm is at a singular pose and some direction is lost.
    """
    J = jacobian(q)
    return float(np.sqrt(max(np.linalg.det(J @ J.T), 0.0)))


def condition_number(q) -> float:
    """Ratio of the largest to the smallest singular value of J.

    1 is perfect conditioning; large numbers mean the arm is close to a
    singular pose and small joint errors turn into large tool errors.
    """
    s = np.linalg.svd(jacobian(q), compute_uv=False)
    return float(s[0] / s[-1])


if __name__ == "__main__":
    q = HOME_Q
    J = jacobian(q)
    print("Jacobian at the home configuration (6x7):")
    print(np.round(J, 3))

    print("largest difference from central differences:",
          f"{np.abs(J - jacobian_numeric(q)).max():.2e}")

    # Move every joint at 0.1 rad/s and read the tool velocity off the matrix.
    q_dot = np.full(N_JOINTS, 0.1)
    v = fk_jacobian_velocity(q, q_dot)
    print("tool linear velocity [m/s] :", np.round(v[:3], 4))
    print("tool angular velocity [rad/s]:", np.round(v[3:], 4))

    print("manipulability :", round(manipulability(q), 4))
    print("condition number:", round(condition_number(q), 2))
