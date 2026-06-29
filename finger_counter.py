import time
import cv2
import mediapipe as mp

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

MODEL_PATH = "hand_landmarker.task"

FINGER_TIPS = [8, 12, 16, 20]
FINGER_PIPS = [6, 10, 14, 18]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def create_landmarker():
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
    )
    return HandLandmarker.create_from_options(options)


def count_fingers(landmarks):
    count = sum(
        1 for tip, pip in zip(FINGER_TIPS, FINGER_PIPS)
        if landmarks[tip].y < landmarks[pip].y
    )
    if landmarks[4].x > landmarks[3].x:
        count += 1
    return count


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
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    timestamp_ms = int(time.time() * 1000)
    return landmarker.detect_for_video(mp_image, timestamp_ms)


def run(cap, landmarker):
    while cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        result = process_frame(frame, landmarker)
        finger_count = 0

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            draw_hand(frame, landmarks)
            finger_count = count_fingers(landmarks)

        draw_finger_count(frame, finger_count)
        cv2.imshow("Finger Counter", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break


def main():
    cap = cv2.VideoCapture(0)
    with create_landmarker() as landmarker:
        run(cap, landmarker)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
