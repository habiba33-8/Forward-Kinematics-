"""
Route 2 - forward kinematics by a geometric construction, with no matrices.

The idea
--------
Stand at the robot's base and look at the arm.  The first joint (the waist)
only decides which way the arm faces, so it fixes two directions in the floor
plane: a radial one pointing away from the base, and a lateral one pointing
sideways.  Everything else happens inside the vertical plane that contains
those two directions.  Inside that plane the arm is a chain of straight
segments of known length, so the tool position is just a sum of vectors:

    p = d1*e_z + 0.316*u2 + 0.0825*R3x - 0.0825*R4x + 0.384*R4y + 0.088*R6x + 0.2104*R7z

Each term is a length times a unit direction.  Adding them up gives the
position; the directions themselves give the orientation.  There is no matrix
multiplication anywhere in this file, which is the whole point of the route:
it shows the same answer coming out of plain geometry.

Why the arm is not a flat two-link chain
----------------------------------------
The Panda has two elbow offsets of 0.0825 m pointing along the lateral
direction, in opposite senses (terms 3 and 4 above).  Without them the arm
would be planar and the sum would be three terms shorter.

Run this file on its own to compare it with the matrix chain:

    python3 fk_geometric.py
"""

from __future__ import annotations

import numpy as np

from franka_model import (
    DH,
    FLANGE_OFFSET,
    HOME_Q,
    N_JOINTS,
    TOOL_OFFSET,
    check_joint_vector,
    tool_frame,
)

# ---------------------------------------------------------------------------
# The link lengths, read straight off the DH table so there is only one place
# in the project where a length is written down.
# ---------------------------------------------------------------------------
D1 = DH[0, 2]          # 0.333    base -> shoulder
L_UPPER = DH[2, 2]     # 0.316    shoulder -> elbow
L_ELBOW = DH[3, 1]     # 0.0825   the two elbow offsets
L_WRIST = DH[4, 2]     # 0.384    elbow -> wrist
L_HAND = DH[6, 1]      # 0.088    wrist -> hand
L_TOOL = FLANGE_OFFSET + TOOL_OFFSET   # 0.2104  hand -> tool centre point


def fk_geometric(q) -> np.ndarray:
    """Pose of the tool centre point (4x4), built from link vectors."""
    q = check_joint_vector(q)
    s, c = np.sin(q), np.cos(q)          # all sines and cosines at once

    # --- step 1: the waist frame -----------------------------------------
    # e_r points away from the base in the floor plane, e_l sideways, e_z up.
    e_r = np.array([c[0], s[0], 0.0])
    e_l = np.array([-s[0], c[0], 0.0])
    e_z = np.array([0.0, 0.0, 1.0])

    # --- step 2: the shoulder joint (q2) tilts the arm plane --------------
    # u2 is the direction of the upper arm, w2 the perpendicular inside the
    # same vertical plane.
    w2 = c[1] * e_r - s[1] * e_z          # frame 2 x axis
    u2 = s[1] * e_r + c[1] * e_z          # frame 2 z axis, along the upper arm

    # --- step 3: the elbow (q3) turns about the lateral direction ---------
    R3x = c[2] * w2 + s[2] * e_l
    R3y = -s[2] * w2 + c[2] * e_l
    R3z = u2

    # --- step 4: the forearm (q4) ----------------------------------------
    R4x = c[3] * R3x + s[3] * R3z
    R4y = -s[3] * R3x + c[3] * R3z
    R4z = -R3y

    # --- step 5: the wrist (q5, q6) --------------------------------------
    R6x = c[4] * c[5] * R4x + s[5] * R4y - s[4] * c[5] * R4z
    R6y = -s[5] * c[4] * R4x + c[5] * R4y + s[5] * s[4] * R4z
    R6z = s[4] * R4x + c[4] * R4z

    # --- step 6: the hand (q7) -------------------------------------------
    R7x = c[6] * R6x + s[6] * R6z
    R7y = -s[6] * R6x + c[6] * R6z
    R7z = -R6y

    # --- step 7: add the link vectors ------------------------------------
    # Seven terms, each a known length times a unit direction.
    p = (D1 * e_z
         + L_UPPER * u2
         + L_ELBOW * R3x
         - L_ELBOW * R4x
         + L_WRIST * R4y
         + L_HAND * R6x
         + L_TOOL * R7z)

    # --- step 8: the three direction vectors are the columns of R7 -------
    R7 = np.column_stack([R7x, R7y, R7z])
    return tool_frame(R7, p)


if __name__ == "__main__":
    from fk_dh import fk

    T = fk_geometric(HOME_Q)
    print("geometric route, home configuration")
    print("tool position [m] :", np.round(T[:3, 3], 4))
    print("tool z axis  [m]  :", np.round(T[:3, 2], 4))

    # Check it against the matrix chain over 500 random reachable poses.
    rng = np.random.default_rng(0)
    from franka_model import Q_MAX, Q_MIN

    worst = 0.0
    for _ in range(500):
        q = rng.uniform(Q_MIN * 0.8, Q_MAX * 0.8)
        worst = max(worst, np.abs(fk(q) - fk_geometric(q)).max())
    print("largest difference from the DH chain over 500 poses:", f"{worst:.2e}")
