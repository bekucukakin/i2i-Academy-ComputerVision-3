"""Unit tests for finger_counter.py.

Run with:
    pytest test_finger_counter.py -v

No camera or MediaPipe model required — all tests use synthetic landmark data.
"""

import math
from collections import namedtuple

import pytest

from finger_counter import (
    FINGER_JOINTS,
    FINGER_OPEN_COS,
    FINGER_LENGTH_RATIOS,
    THUMB_DISTANCE_RATIO,
    THUMB_LATERAL_RATIO,
    CountStabilizer,
    Point,
    _distance_2d,
    _finger_debug_values,
    _hand_up_unit_vector,
    _palm_center,
    _palm_width,
    _thumb_debug_values,
    count_fingers,
    is_finger_extended,
    is_thumb_open,
)

# ---------------------------------------------------------------------------
# Minimal landmark stub — mirrors MediaPipe NormalizedLandmark (x, y, z only)
# ---------------------------------------------------------------------------

_LM = namedtuple("_LM", ["x", "y", "z"])

# ---------------------------------------------------------------------------
# Hand fixtures
#
# Coordinate space: x/y in [0, 1], y increases downward (MediaPipe convention).
# Wrist sits at the bottom; fingertips point upward (lower y).
#
# Pre-computed values for assertions:
#   palm_width  = dist(lm[5], lm[17]) = sqrt(0.09 + 0.0025) ≈ 0.304
#   hand_up vec = wrist(0) → middle_MCP(9) = (0, -0.30, 0) → normalised (0, -1, 0)
# ---------------------------------------------------------------------------


def _open_hand():
    """All 5 fingers fully extended."""
    lm = [None] * 21
    lm[0]  = _LM(0.50, 0.90, 0.0)  # wrist
    lm[1]  = _LM(0.35, 0.80, 0.0)  # thumb CMC
    lm[2]  = _LM(0.28, 0.70, 0.0)  # thumb MCP
    lm[3]  = _LM(0.22, 0.63, 0.0)  # thumb IP
    lm[4]  = _LM(0.15, 0.58, 0.0)  # thumb TIP  (extended sideways-left)
    lm[5]  = _LM(0.40, 0.62, 0.0)  # index MCP
    lm[6]  = _LM(0.40, 0.47, 0.0)
    lm[7]  = _LM(0.40, 0.36, 0.0)
    lm[8]  = _LM(0.40, 0.25, 0.0)  # index TIP   — ratio 1.22 × width ✓
    lm[9]  = _LM(0.50, 0.60, 0.0)  # middle MCP
    lm[10] = _LM(0.50, 0.44, 0.0)
    lm[11] = _LM(0.50, 0.33, 0.0)
    lm[12] = _LM(0.50, 0.22, 0.0)  # middle TIP  — ratio 1.25 × width ✓
    lm[13] = _LM(0.60, 0.62, 0.0)  # ring MCP
    lm[14] = _LM(0.60, 0.47, 0.0)
    lm[15] = _LM(0.60, 0.36, 0.0)
    lm[16] = _LM(0.60, 0.25, 0.0)  # ring TIP    — ratio 1.22 × width ✓
    lm[17] = _LM(0.70, 0.67, 0.0)  # pinky MCP
    lm[18] = _LM(0.70, 0.55, 0.0)
    lm[19] = _LM(0.70, 0.47, 0.0)
    lm[20] = _LM(0.70, 0.38, 0.0)  # pinky TIP   — ratio 0.95 × width ✓
    return lm


def _closed_hand():
    """Same skeleton; all fingertips curled into a fist, thumb resting on palm."""
    lm = list(_open_hand())
    lm[4]  = _LM(0.45, 0.62, 0.0)  # thumb TIP  → resting on index MCP
    lm[8]  = _LM(0.45, 0.70, 0.0)  # index TIP  → curled below MCP
    lm[12] = _LM(0.52, 0.70, 0.0)  # middle TIP → curled
    lm[16] = _LM(0.62, 0.70, 0.0)  # ring TIP   → curled
    lm[20] = _LM(0.72, 0.73, 0.0)  # pinky TIP  → curled
    return lm


# ===========================================================================
# CountStabilizer
# ===========================================================================

class TestCountStabilizer:

    def test_single_value_returned_immediately(self):
        s = CountStabilizer(window=5)
        assert s.update(3) == 3

    def test_majority_beats_minority(self):
        s = CountStabilizer(window=5)
        for _ in range(3):
            s.update(5)
        s.update(3)
        assert s.update(3) == 5  # 3× 5 beats 2× 3

    def test_old_values_expire_when_window_full(self):
        s = CountStabilizer(window=3)
        s.update(0)
        s.update(0)
        s.update(0)
        # Three 0s fill the window; three 1s should completely evict them.
        s.update(1)
        s.update(1)
        assert s.update(1) == 1

    def test_reset_clears_history(self):
        s = CountStabilizer(window=5)
        for _ in range(4):
            s.update(5)
        s.reset()
        # After reset, a single new value must win with no prior history.
        assert s.update(0) == 0

    def test_window_size_is_respected(self):
        s = CountStabilizer(window=4)
        for _ in range(4):
            s.update(2)
        # Overwrite all 4 slots with 7.
        for _ in range(4):
            s.update(7)
        assert s.update(7) == 7


# ===========================================================================
# Geometry primitives
# ===========================================================================

class TestDistance2d:

    def test_zero_distance_same_point(self):
        p = Point(0.3, 0.7)
        assert _distance_2d(p, p) == 0.0

    def test_pythagorean_3_4_5(self):
        a = Point(0.0, 0.0)
        b = Point(0.03, 0.04)  # 3-4-5 triangle scaled by 0.01
        assert abs(_distance_2d(a, b) - 0.05) < 1e-9

    def test_horizontal_distance(self):
        a = _LM(0.2, 0.5, 0.0)
        b = _LM(0.6, 0.5, 0.0)
        assert abs(_distance_2d(a, b) - 0.4) < 1e-9


class TestPalmCenter:

    def test_uniform_landmarks_return_same_point(self):
        """Center of identical landmarks must equal that landmark's position."""
        lm = [_LM(0.5, 0.5, 0.0)] * 21
        c = _palm_center(lm)
        assert abs(c.x - 0.5) < 1e-9
        assert abs(c.y - 0.5) < 1e-9

    def test_center_uses_correct_landmark_indices(self):
        """Only landmarks 0, 5, 9, 13, 17 must contribute to the average."""
        lm = [_LM(99.0, 99.0, 0.0)] * 21  # sentinel values everywhere
        # Override only the 5 landmarks that define palm center
        for idx in (0, 5, 9, 13, 17):
            lm[idx] = _LM(0.5, 0.5, 0.0)
        c = _palm_center(lm)
        assert abs(c.x - 0.5) < 1e-9
        assert abs(c.y - 0.5) < 1e-9


class TestHandUpVector:

    def test_result_is_unit_vector(self):
        ux, uy, uz = _hand_up_unit_vector(_open_hand())
        assert abs(math.sqrt(ux**2 + uy**2 + uz**2) - 1.0) < 1e-9

    def test_direction_is_upward_for_upright_hand(self):
        """In screen coords y increases downward, so 'up' means negative y."""
        _, uy, _ = _hand_up_unit_vector(_open_hand())
        assert uy < 0

    def test_palm_width_is_positive(self):
        assert _palm_width(_open_hand()) > 0


# ===========================================================================
# Finger extension
# ===========================================================================

class TestIsFingerExtended:

    def test_all_four_fingers_extended_in_open_hand(self):
        lm = _open_hand()
        for mcp, tip in FINGER_JOINTS:
            assert is_finger_extended(lm, mcp, tip), \
                f"Expected extended but got False: MCP={mcp} TIP={tip}"

    def test_all_four_fingers_curled_in_closed_hand(self):
        lm = _closed_hand()
        for mcp, tip in FINGER_JOINTS:
            assert not is_finger_extended(lm, mcp, tip), \
                f"Expected curled but got True: MCP={mcp} TIP={tip}"

    def test_direction_ok_but_length_too_short_returns_false(self):
        """Finger points upward but barely moves — fails the length check."""
        lm = list(_open_hand())
        # Index TIP only 0.02 above MCP; ratio ≈ 0.066, well below 0.50 threshold.
        lm[8] = _LM(lm[5].x, lm[5].y - 0.02, 0.0)
        assert not is_finger_extended(lm, 5, 8)

    def test_length_ok_but_direction_wrong_returns_false(self):
        """Finger extends far from MCP but points downward — fails direction check."""
        lm = list(_open_hand())
        # Index TIP well below MCP (downward); len_2d / width ≈ 1.15 but cos = -1.
        lm[8] = _LM(lm[5].x, lm[5].y + 0.35, 0.0)
        assert not is_finger_extended(lm, 5, 8)

    def test_per_finger_length_thresholds_applied(self):
        """Each finger uses its own threshold from FINGER_LENGTH_RATIOS."""
        lm = list(_open_hand())
        # Place every TIP at exactly (mcp.y - palm_width * threshold):
        # just barely NOT meeting the threshold (× 0.98 → should fail length).
        width = _palm_width(lm)
        for mcp_idx, tip_idx in FINGER_JOINTS:
            mcp = lm[mcp_idx]
            threshold = FINGER_LENGTH_RATIOS[tip_idx]
            lm[tip_idx] = _LM(mcp.x, mcp.y - width * threshold * 0.98, 0.0)
        for mcp_idx, tip_idx in FINGER_JOINTS:
            assert not is_finger_extended(lm, mcp_idx, tip_idx), \
                f"Should fail length at 0.98× threshold: TIP={tip_idx}"


# ===========================================================================
# Thumb
# ===========================================================================

class TestIsThumbOpen:

    def test_extended_thumb_detected_as_open(self):
        assert is_thumb_open(_open_hand())

    def test_closed_thumb_detected_as_closed(self):
        assert not is_thumb_open(_closed_hand())

    def test_zero_palm_width_returns_false(self):
        """Guard against division-by-zero when landmarks are degenerate."""
        lm = [_LM(0.5, 0.5, 0.0)] * 21  # all landmarks at same point → width = 0
        assert not is_thumb_open(lm)


# ===========================================================================
# count_fingers (integration)
# ===========================================================================

class TestCountFingers:

    def test_open_hand_counts_five(self):
        assert count_fingers(_open_hand()) == 5

    def test_closed_hand_counts_zero(self):
        assert count_fingers(_closed_hand()) == 0

    def test_only_index_extended_counts_one(self):
        lm = list(_closed_hand())
        # Restore only index TIP to its extended position
        lm[8] = _open_hand()[8]
        assert count_fingers(lm) == 1


# ===========================================================================
# Debug helpers
# ===========================================================================

class TestDebugValues:

    def test_finger_debug_cos_in_valid_range(self):
        lm = _open_hand()
        for mcp, tip in FINGER_JOINTS:
            dv = _finger_debug_values(lm, mcp, tip)
            assert -1.0 <= dv["cos"] <= 1.0, \
                f"cos out of [-1, 1] for MCP={mcp} TIP={tip}: {dv['cos']}"
            assert dv["len_ratio"] >= 0.0

    def test_finger_debug_extended_cos_above_threshold(self):
        """Open-hand cos values must exceed FINGER_OPEN_COS for all 4 fingers."""
        lm = _open_hand()
        for mcp, tip in FINGER_JOINTS:
            dv = _finger_debug_values(lm, mcp, tip)
            assert dv["cos"] > FINGER_OPEN_COS, \
                f"cos={dv['cos']:.3f} not above {FINGER_OPEN_COS} for TIP={tip}"

    def test_finger_debug_len_ratio_above_threshold(self):
        """Open-hand len_ratio values must exceed per-finger thresholds."""
        lm = _open_hand()
        for mcp, tip in FINGER_JOINTS:
            dv = _finger_debug_values(lm, mcp, tip)
            thr = FINGER_LENGTH_RATIOS[tip]
            assert dv["len_ratio"] > thr, \
                f"len_ratio={dv['len_ratio']:.3f} not above {thr} for TIP={tip}"

    def test_thumb_debug_returns_expected_keys(self):
        tv = _thumb_debug_values(_open_hand())
        assert "tip_idx_ratio" in tv
        assert "lateral_proj" in tv

    def test_thumb_debug_open_hand_values_above_thresholds(self):
        tv = _thumb_debug_values(_open_hand())
        assert tv["tip_idx_ratio"] > THUMB_DISTANCE_RATIO, \
            f"tip_idx_ratio={tv['tip_idx_ratio']:.3f} not above {THUMB_DISTANCE_RATIO}"
        assert tv["lateral_proj"] > THUMB_LATERAL_RATIO, \
            f"lateral_proj={tv['lateral_proj']:.3f} not above {THUMB_LATERAL_RATIO}"

    def test_thumb_debug_empty_when_palm_degenerate(self):
        """All landmarks at same point → width = 0 → should return empty dict."""
        lm = [_LM(0.5, 0.5, 0.0)] * 21
        assert _thumb_debug_values(lm) == {}
