"""
Route 3 - forward kinematics as scalar equations.

The idea
--------
Take the same chain as the matrix route, but refuse to keep anything as a
matrix.  Every direction in the arm is written as three plain numbers:

    radial    - pointing away from the base, in the floor plane
    lateral   - pointing sideways, in the floor plane
    vertical  - pointing up

Then the whole arm is a list of numbers that are multiplied by link lengths
and added up, and only at the very end are the radial and lateral sums turned
into x and y by the waist angle q1:

    x = c1*radial - s1*lateral
    y = s1*radial + c1*lateral
    z = d1 + vertical

That is the expanded form of the matrix product: no matrix multiplication, no
cross products, twelve scalar expressions in total (nine for the rotation,
three for the position).  It is the route you can check with a pocket
calculator, which is why it is the one that catches a sign error fastest.

Run this file on its own to compare it with the matrix chain:

    python3 fk_algebraic.py
"""

from __future__ import annotations

import numpy as np

from franka_model import (
    DH,
    FLANGE_OFFSET,
    HOME_Q,
    TOOL_OFFSET,
    check_joint_vector,
    tool_frame,
)

# The same link lengths as the geometric route, again read off the DH table.
D1 = DH[0, 2]          # 0.333
L_UPPER = DH[2, 2]     # 0.316
L_ELBOW = DH[3, 1]     # 0.0825
L_WRIST = DH[4, 2]     # 0.384
L_HAND = DH[6, 1]      # 0.088
L_TOOL = FLANGE_OFFSET + TOOL_OFFSET   # 0.2104


def fk_algebraic(q) -> np.ndarray:
    """Pose of the tool centre point (4x4), written out as scalar equations."""
    q = check_joint_vector(q)
    s, c = np.sin(q), np.cos(q)
    s1, s2, s3, s4, s5, s6, s7 = s
    c1, c2, c3, c4, c5, c6, c7 = c

    # --- step 1: the two directions that carry the whole arm --------------
    # u2 is the upper arm, w2 the direction perpendicular to it in the same
    # vertical plane.  Both are (radial, lateral, vertical) triples, and the
    # lateral part of both is zero: the arm plane does not lean sideways
    # until the elbow and the wrist joints turn it.
    u2 = (s2, 0.0, c2)                                     # upper arm
    w2 = (c2, 0.0, -s2)                                    # frame 2 x axis

    # --- step 2: elbow joint q3 -------------------------------------------
    r3x = (c3 * w2[0], s3, c3 * w2[2])                      # frame 3 x axis
    r3y = (-s3 * w2[0], c3, -s3 * w2[2])
    r3z = u2

    # --- step 3: forearm joint q4 -----------------------------------------
    r4x = tuple(c4 * a + s4 * b for a, b in zip(r3x, r3z))
    r4y = tuple(-s4 * a + c4 * b for a, b in zip(r3x, r3z))
    r4z = tuple(-v for v in r3y)

    # --- step 4: wrist joints q5 and q6 -----------------------------------
    r6x = tuple(c5 * c6 * a + s6 * b - s5 * c6 * cc for a, b, cc in zip(r4x, r4y, r4z))
    r6y = tuple(-s6 * c5 * a + c6 * b + s6 * s5 * cc for a, b, cc in zip(r4x, r4y, r4z))
    r6z = tuple(s5 * a + c5 * cc for a, cc in zip(r4x, r4z))

    # --- step 5: hand joint q7 --------------------------------------------
    r7x = tuple(c7 * a + s7 * b for a, b in zip(r6x, r6z))
    r7y = tuple(-s7 * a + c7 * b for a, b in zip(r6x, r6z))
    r7z = tuple(-v for v in r6y)

    # --- step 6: add the six link vectors, component by component ---------
    # Each term is (length, direction).  The two elbow offsets have opposite
    # signs, which is what makes the arm non-planar.
    terms = [(L_UPPER, u2), (L_ELBOW, r3x), (-L_ELBOW, r4x),
             (L_WRIST, r4y), (L_HAND, r6x), (L_TOOL, r7z)]
    radial = sum(k * v[0] for k, v in terms)
    lateral = sum(k * v[1] for k, v in terms)
    vertical = D1 + sum(k * v[2] for k, v in terms)

    # --- step 7: turn the two floor-plane numbers into x and y ------------
    p = np.array([c1 * radial - s1 * lateral,
                  s1 * radial + c1 * lateral,
                  vertical])

    # --- step 8: the same rotation, applied to the three axes -------------
    def to_base(v):
        """Rotate a (radial, lateral, vertical) triple into the base frame."""
        return np.array([c1 * v[0] - s1 * v[1],
                         s1 * v[0] + c1 * v[1],
                         v[2]])

    R7 = np.column_stack([to_base(r7x), to_base(r7y), to_base(r7z)])
    return tool_frame(R7, p)


if __name__ == "__main__":
    from fk_dh import fk
    from franka_model import Q_MAX, Q_MIN

    T = fk_algebraic(HOME_Q)
    print("algebraic route, home configuration")
    print("tool position [m] :", np.round(T[:3, 3], 4))

    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(500):
        q = rng.uniform(Q_MIN * 0.8, Q_MAX * 0.8)
        worst = max(worst, np.abs(fk(q) - fk_algebraic(q)).max())
    print("largest difference from the DH chain over 500 poses:", f"{worst:.2e}")
