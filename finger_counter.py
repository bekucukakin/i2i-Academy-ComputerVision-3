import math
import os
import time
from collections import Counter, deque
import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "hand_landmarker.task"
_START_TIME = time.monotonic()

# (MCP, PIP, TIP) — angle measured at PIP joint
FINGER_JOINTS = [
    (5, 6, 8),
    (9, 10, 12),
    (13, 14, 16),
    (17, 18, 20),
]

FINGER_OPEN_ANGLE = 145.0
THUMB_STRAIGHT_ANGLE = 135.0
THUMB_TO_INDEX_RATIO = 0.70
THUMB_TO_CENTER_RATIO = 0.75
THUMB_LATERAL_RATIO = 0.30
DUPLICATE_THRESHOLD = 0.08
STABILIZE_FRAMES = 5

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

_count_history: deque = deque(maxlen=STABILIZE_FRAMES)


def get_timestamp_ms():
    return int((time.monotonic() - _START_TIME) * 1000)


def vector_angle_3d(ax, ay, az, bx, by, bz):
    dot = ax * bx + ay * by + az * bz
    mag = ((ax**2 + ay**2 + az**2) ** 0.5) * ((bx**2 + by**2 + bz**2) ** 0.5)
    if mag == 0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / mag))))


def joint_angle(a, b, c):
    """Angle in degrees at landmark b using 3D coordinates."""
    return vector_angle_3d(
        a.x - b.x, a.y - b.y, a.z - b.z,
        c.x - b.x, c.y - b.y, c.z - b.z,
    )


def distance_2d(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def vector_angle_2d(ax, ay, bx, by):
    dot = ax * bx + ay * by
    mag = ((ax**2 + ay**2) ** 0.5) * ((bx**2 + by**2) ** 0.5)
    if mag == 0:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, dot / mag))))


def joint_angle_2d(a, b, c):
    return vector_angle_2d(a.x - b.x, a.y - b.y, c.x - b.x, c.y - b.y)


def palm_center(landmarks):
    ids = [0, 5, 9, 13, 17]
    cx = sum(landmarks[i].x for i in ids) / len(ids)
    cy = sum(landmarks[i].y for i in ids) / len(ids)

    class _Point:
        x = cx
        y = cy

    return _Point()


def is_thumb_open(landmarks):
    """Thumb is open if all four conditions hold:
    (1) IP joint is straight, (2) tip is far from index MCP,
    (3) tip is far from palm center, (4) thumb extends laterally along palm-width axis.
    2D is intentional — MediaPipe z is noisy when the back of the hand faces the camera."""
    index_mcp = landmarks[5]
    pinky_mcp = landmarks[17]

    palm_width = distance_2d(index_mcp, pinky_mcp)
    if palm_width == 0:
        return False

    thumb_mcp = landmarks[2]
    thumb_tip = landmarks[4]
    center = palm_center(landmarks)

    thumb_angle = joint_angle_2d(thumb_mcp, landmarks[3], thumb_tip)
    thumb_to_index_ratio = distance_2d(thumb_tip, index_mcp) / palm_width
    thumb_to_center_ratio = distance_2d(thumb_tip, center) / palm_width

    axis_x = index_mcp.x - pinky_mcp.x
    axis_y = index_mcp.y - pinky_mcp.y
    axis_len = (axis_x ** 2 + axis_y ** 2) ** 0.5
    if axis_len == 0:
        return False

    thumb_vx = thumb_tip.x - thumb_mcp.x
    thumb_vy = thumb_tip.y - thumb_mcp.y
    lateral_ratio = abs(thumb_vx * axis_x + thumb_vy * axis_y) / (axis_len * palm_width)

    return (
        thumb_angle > THUMB_STRAIGHT_ANGLE
        and thumb_to_index_ratio > THUMB_TO_INDEX_RATIO
        and thumb_to_center_ratio > THUMB_TO_CENTER_RATIO
        and lateral_ratio > THUMB_LATERAL_RATIO
    )


def hand_centroid(landmarks):
    x = sum(lm.x for lm in landmarks) / len(landmarks)
    y = sum(lm.y for lm in landmarks) / len(landmarks)
    return (x, y)


def is_duplicate(centroid, accepted):
    return any(
        abs(centroid[0] - c[0]) < DUPLICATE_THRESHOLD
        and abs(centroid[1] - c[1]) < DUPLICATE_THRESHOLD
        for c in accepted
    )


def count_fingers(landmarks):
    count = sum(
        1 for mcp, pip, tip in FINGER_JOINTS
        if joint_angle(landmarks[mcp], landmarks[pip], landmarks[tip]) > FINGER_OPEN_ANGLE
    )
    if is_thumb_open(landmarks):
        count += 1
    return count


def stabilize(count):
    _count_history.append(count)
    return Counter(_count_history).most_common(1)[0][0]


def reset_stabilizer():
    _count_history.clear()


def create_landmarker():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found: '{MODEL_PATH}'. Place it in the project directory.")
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=2,
    )
    return HandLandmarker.create_from_options(options)


def draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)
    for point in points:
        cv2.circle(frame, point, 5, (255, 0, 0), -1)


def draw_finger_count(frame, count):
    cv2.putText(
        frame,
        f"Fingers: {count}",
        (30, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        2,
        (0, 255, 0),
        3,
    )


def process_frame(frame, landmarker):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    return landmarker.detect_for_video(mp_image, get_timestamp_ms())


def run(cap, landmarker):
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        result = process_frame(frame, landmarker)
        raw_count = 0

        if result.hand_landmarks:
            accepted_centroids = []
            for landmarks in result.hand_landmarks:
                centroid = hand_centroid(landmarks)
                if is_duplicate(centroid, accepted_centroids):
                    continue
                accepted_centroids.append(centroid)
                draw_hand(frame, landmarks)
                raw_count += count_fingers(landmarks)
            display_count = stabilize(raw_count)
        else:
            reset_stabilizer()
            display_count = 0

        draw_finger_count(frame, display_count)
        cv2.imshow("Finger Counter", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


def main():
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
