import csv
import math
import os
import time
from collections import Counter, deque
from typing import NamedTuple

import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "hand_landmarker.task"
_START_TIME = time.monotonic()

# (MCP index, TIP index) for the four non-thumb fingers
FINGER_JOINTS = [(5, 8), (9, 12), (13, 16), (17, 20)]

# cos(60°) = 0.5: finger tip must align within 60° of the hand's longitudinal axis
FINGER_OPEN_COS = 0.5
# Per-finger MCP-to-TIP / palm-width thresholds.
# Pinky is anatomically shorter so gets a lower ratio; others tuned empirically.
# Extended fingers: ~0.6-1.0x palm width. Curled fingers: ~0.2-0.4x.
FINGER_LENGTH_RATIOS = {
    8:  0.50,   # index
    12: 0.52,   # middle
    16: 0.50,   # ring
    20: 0.45,   # pinky  — shortest finger, needs lower threshold
}
# Thumb tip must be at least this fraction of palm-width away from index MCP
THUMB_DISTANCE_RATIO = 0.70
# Thumb tip must project at least this fraction of palm-width in the outward direction.
# Closed thumbs score around -0.7 to -1.3; 0.20 keeps a wide safety margin while
# avoiding the narrow oscillation zone that formed at the old 0.25 boundary.
THUMB_LATERAL_RATIO = 0.20

STABILIZE_FRAMES = 6

# Short display names keyed by TIP landmark index — shared by logger and overlay
_FINGER_NAMES = {8: "idx", 12: "mid", 16: "rng", 20: "pnk"}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


class Point(NamedTuple):
    x: float
    y: float


def get_timestamp_ms() -> int:
    return int((time.monotonic() - _START_TIME) * 1000)


def _distance_2d(a, b) -> float:
    return math.hypot(a.x - b.x, a.y - b.y)


def _hand_up_unit_vector(landmarks) -> tuple:
    """Unit vector from wrist (0) to middle MCP (9) — the hand's longitudinal axis."""
    wrist, mid_mcp = landmarks[0], landmarks[9]
    v = (mid_mcp.x - wrist.x, mid_mcp.y - wrist.y, mid_mcp.z - wrist.z)
    mag = math.sqrt(v[0] ** 2 + v[1] ** 2 + v[2] ** 2)
    return (v[0] / mag, v[1] / mag, v[2] / mag) if mag > 0 else (0.0, -1.0, 0.0)


def _palm_center(landmarks) -> Point:
    ids = [0, 5, 9, 13, 17]
    return Point(
        sum(landmarks[i].x for i in ids) / len(ids),
        sum(landmarks[i].y for i in ids) / len(ids),
    )


def _palm_width(landmarks) -> float:
    return _distance_2d(landmarks[5], landmarks[17])


def is_finger_extended(landmarks, mcp_idx: int, tip_idx: int) -> bool:
    """True when the finger passes both a direction test and a length test.

    Direction uses 3D (including z) so the cosine is rotation-invariant even
    when the hand tilts toward/away from the camera.
    Length uses 2D to match palm_width (also 2D) and avoid noisy MediaPipe z
    values inflating the ratio on back-of-hand views.
    """
    up = _hand_up_unit_vector(landmarks)
    mcp, tip = landmarks[mcp_idx], landmarks[tip_idx]
    d = (tip.x - mcp.x, tip.y - mcp.y, tip.z - mcp.z)

    finger_len_3d = math.sqrt(d[0] ** 2 + d[1] ** 2 + d[2] ** 2)
    if finger_len_3d == 0:
        return False
    direction_ok = (d[0]*up[0] + d[1]*up[1] + d[2]*up[2]) / finger_len_3d > FINGER_OPEN_COS

    finger_len_2d = math.hypot(d[0], d[1])
    width = _palm_width(landmarks)
    required = FINGER_LENGTH_RATIOS.get(tip_idx, 0.50)
    length_ok = width > 0 and (finger_len_2d / width) > required

    return direction_ok and length_ok


def is_thumb_open(landmarks) -> bool:
    """True when the thumb extends outward away from the palm.

    'Outward' is defined by palm-center → thumb-MCP (landmark 2).
    MCP sits at the thumb knuckle (same height as palm), so the vector reliably
    points toward the thumb side for both left/right hands without needing handedness.
    Using CMC (landmark 1) was wrong — it sits near the wrist and biases the
    outward vector downward, flipping the dot product negative for extended thumbs.
    2D intentional — MediaPipe z is noisy for the thumb on back-of-hand views.
    """
    width = _palm_width(landmarks)
    if width == 0:
        return False

    center = _palm_center(landmarks)
    thumb_mcp = landmarks[2]
    thumb_tip = landmarks[4]

    out_x = thumb_mcp.x - center.x
    out_y = thumb_mcp.y - center.y
    out_len = math.hypot(out_x, out_y)
    if out_len == 0:
        return False

    tip_vx = thumb_tip.x - thumb_mcp.x
    tip_vy = thumb_tip.y - thumb_mcp.y
    lateral_proj = (tip_vx * out_x + tip_vy * out_y) / (out_len * width)
    tip_to_index_ratio = _distance_2d(thumb_tip, landmarks[5]) / width

    return tip_to_index_ratio > THUMB_DISTANCE_RATIO and lateral_proj > THUMB_LATERAL_RATIO


def _finger_debug_values(landmarks, mcp_idx: int, tip_idx: int) -> dict:
    """Return raw direction_cos and len_ratio for one finger (debug only)."""
    up = _hand_up_unit_vector(landmarks)
    mcp, tip = landmarks[mcp_idx], landmarks[tip_idx]
    d = (tip.x - mcp.x, tip.y - mcp.y, tip.z - mcp.z)
    len_3d = math.sqrt(d[0]**2 + d[1]**2 + d[2]**2)
    if len_3d == 0:
        return {"cos": 0.0, "len_ratio": 0.0}
    cos_val = (d[0]*up[0] + d[1]*up[1] + d[2]*up[2]) / len_3d
    width = _palm_width(landmarks)
    len_ratio = math.hypot(d[0], d[1]) / width if width > 0 else 0.0
    return {"cos": cos_val, "len_ratio": len_ratio}


def _thumb_debug_values(landmarks) -> dict:
    width = _palm_width(landmarks)
    if width == 0:
        return {}
    center = _palm_center(landmarks)
    thumb_mcp, thumb_tip = landmarks[2], landmarks[4]

    out_x = thumb_mcp.x - center.x
    out_y = thumb_mcp.y - center.y
    out_len = math.hypot(out_x, out_y)
    if out_len == 0:
        return {}

    tip_vx = thumb_tip.x - thumb_mcp.x
    tip_vy = thumb_tip.y - thumb_mcp.y
    return {
        "tip_idx_ratio": _distance_2d(thumb_tip, landmarks[5]) / width,
        "lateral_proj": (tip_vx * out_x + tip_vy * out_y) / (out_len * width),
    }


class DebugLogger:
    """Logs per-finger and thumb calibration values to a timestamped CSV file.

    Each debug session gets its own file (debug_YYYYMMDD_HHMMSS.csv) so no
    previous run is overwritten. Open in a spreadsheet to compare cos/len_ratio
    values against the threshold constants and diagnose missed fingers.
    """

    def __init__(self) -> None:
        self.path: str = ""
        self._file = None
        self._writer = None

    def open(self) -> None:
        self.path = time.strftime("debug_%Y%m%d_%H%M%S.csv")
        self._file = open(self.path, "w", newline="", buffering=1)
        self._writer = csv.writer(self._file)
        header = ["timestamp_ms", "hand_idx"]
        for mcp, tip in FINGER_JOINTS:
            name = _FINGER_NAMES[tip]
            threshold = FINGER_LENGTH_RATIOS[tip]
            header += [f"{name}_cos(>{FINGER_OPEN_COS})", f"{name}_len(>{threshold})", f"{name}_ok"]
        header += [
            f"thumb_dist(>{THUMB_DISTANCE_RATIO})",
            f"thumb_lat(>{THUMB_LATERAL_RATIO})",
            "thumb_ok",
        ]
        self._writer.writerow(header)
        print(f"[debug] logging to {self.path}")

    def log(self, timestamp_ms: int, hand_idx: int, landmarks) -> None:
        if self._writer is None:
            return
        row = [timestamp_ms, hand_idx]
        terminal_parts = [f"h{hand_idx}"]
        for mcp_idx, tip_idx in FINGER_JOINTS:
            fv  = _finger_debug_values(landmarks, mcp_idx, tip_idx)
            ok  = is_finger_extended(landmarks, mcp_idx, tip_idx)
            row += [f"{fv['cos']:.4f}", f"{fv['len_ratio']:.4f}", ok]
            name = _FINGER_NAMES[tip_idx]
            terminal_parts.append(f"{name}={'Y' if ok else 'N'}(c={fv['cos']:.2f},l={fv['len_ratio']:.2f})")
        tv = _thumb_debug_values(landmarks)
        tok = is_thumb_open(landmarks)
        if tv:
            row += [f"{tv['tip_idx_ratio']:.4f}", f"{tv['lateral_proj']:.4f}", tok]
        else:
            row += ["", "", tok]
        terminal_parts.append(f"thm={'Y' if tok else 'N'}")
        self._writer.writerow(row)
        print("  " + "  ".join(terminal_parts))

    def close(self) -> None:
        if self._file:
            self._file.close()
            self._file = None
            self._writer = None


def count_fingers(landmarks) -> int:
    return (
        sum(1 for mcp, tip in FINGER_JOINTS if is_finger_extended(landmarks, mcp, tip))
        + (1 if is_thumb_open(landmarks) else 0)
    )


class CountStabilizer:
    def __init__(self, window: int = STABILIZE_FRAMES) -> None:
        self._history: deque = deque(maxlen=window)

    def update(self, count: int) -> int:
        self._history.append(count)
        return Counter(self._history).most_common(1)[0][0]

    def reset(self) -> None:
        self._history.clear()


def create_landmarker() -> HandLandmarker:
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: '{MODEL_PATH}'. Place it in the project directory."
        )
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
    )
    return HandLandmarker.create_from_options(options)


def draw_hand(frame, landmarks) -> None:
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for pt in points:
        cv2.circle(frame, pt, 5, (255, 0, 0), -1)


def draw_finger_count(frame, count: int) -> None:
    cv2.putText(
        frame, f"Fingers: {count}",
        (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3,
    )


def draw_debug_overlay(frame, landmarks, hand_index: int) -> None:
    y0 = 95 + hand_index * 150
    lines = [f"--- Hand {hand_index + 1} ---"]
    for mcp_idx, tip_idx in FINGER_JOINTS:
        fv   = _finger_debug_values(landmarks, mcp_idx, tip_idx)
        ok   = is_finger_extended(landmarks, mcp_idx, tip_idx)
        name = _FINGER_NAMES[tip_idx]
        thr  = FINGER_LENGTH_RATIOS[tip_idx]
        flag = "Y" if ok else "N"
        lines.append(f"{name}: {flag}  cos={fv['cos']:+.2f}(>{FINGER_OPEN_COS})  len={fv['len_ratio']:.2f}(>{thr})")
    tv = _thumb_debug_values(landmarks)
    if tv:
        tok = is_thumb_open(landmarks)
        lines.append(
            f"thm: {'Y' if tok else 'N'}  dist={tv['tip_idx_ratio']:.2f}(>{THUMB_DISTANCE_RATIO})"
            f"  lat={tv['lateral_proj']:+.2f}(>{THUMB_LATERAL_RATIO})"
        )
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (10, y0 + i * 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)


def process_frame(frame, landmarker, timestamp_ms: int):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return landmarker.detect_for_video(mp_image, timestamp_ms)


def run(cap, landmarker) -> None:
    stabilizer = CountStabilizer()
    logger = DebugLogger()
    debug = False

    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        ts = get_timestamp_ms()
        result = process_frame(frame, landmarker, ts)

        if result.hand_landmarks:
            raw_count = 0
            for i, landmarks in enumerate(result.hand_landmarks):
                draw_hand(frame, landmarks)
                raw_count += count_fingers(landmarks)
                if debug:
                    draw_debug_overlay(frame, landmarks, i)
                    logger.log(ts, i, landmarks)
            display_count = stabilizer.update(raw_count)
        else:
            stabilizer.reset()
            display_count = 0

        draw_finger_count(frame, display_count)
        if debug:
            cv2.putText(frame, f"DEBUG - {logger.path}  (d=off)",
                        (10, frame.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        cv2.imshow("Finger Counter", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("d"):
            debug = not debug
            if debug:
                logger.open()
            else:
                logger.close()
                print(f"[debug] log saved -> {logger.path}")

    logger.close()


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Webcam could not be opened.")
    try:
        with create_landmarker() as landmarker:
            run(cap, landmarker)
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
