# i2i Academy — Computer Vision Homework

Real-time hand detection and finger counter using MediaPipe and OpenCV.

## What it does

- Detects up to 2 hands simultaneously via webcam
- Extracts 21 hand landmarks per hand using MediaPipe HandLandmarker (Tasks API)
- Counts extended fingers using a dual-check algorithm (direction + length)
- Stabilizes the displayed count over a sliding window to suppress flicker
- Optionally logs per-finger diagnostic values to a timestamped CSV file

## Requirements

- Python 3.8+
- opencv-python
- mediapipe
- numpy
- pytest (for running tests)

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Download the MediaPipe hand landmark model into the project directory:

```bash
wget -q https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

## Run

```bash
python3 finger_counter.py
```

| Key | Action |
|-----|--------|
| `q` | Quit |
| `d` | Toggle debug overlay and CSV logging |

## How it works

### Landmarks

MediaPipe returns 21 normalized landmarks (x, y, z in [0, 1]) per hand. Key indices used:

```
0  — wrist
2  — thumb MCP (knuckle)
4  — thumb TIP
5  — index MCP      8  — index TIP
9  — middle MCP    12  — middle TIP
13 — ring MCP      16  — ring TIP
17 — pinky MCP     20  — pinky TIP
```

### Four-finger detection (`is_finger_extended`)

Each non-thumb finger passes **two independent checks**:

**1. Direction check (3D cosine similarity)**

A unit vector is computed from the wrist (landmark 0) to the middle MCP (landmark 9) — this is the hand's longitudinal axis, rotation-invariant regardless of how the hand is tilted. The dot product between this axis and the MCP→TIP vector must exceed `FINGER_OPEN_COS = 0.5` (equivalent to a ±60° cone).

```
direction_ok = dot(mcp_to_tip_3d, hand_up_unit) / |mcp_to_tip_3d| > 0.5
```

3D is used here so the cosine stays accurate when the hand tilts toward/away from the camera.

**2. Length check (2D ratio)**

The 2D projection of the MCP→TIP vector is compared against palm width (distance between landmark 5 and 17). Extended fingers produce ratios of 0.6–1.2×; curled fingers drop to 0.2–0.4×. Each finger has its own threshold because the pinky is anatomically shorter:

```python
FINGER_LENGTH_RATIOS = {
    8:  0.50,   # index
    12: 0.52,   # middle
    16: 0.50,   # ring
    20: 0.45,   # pinky
}
```

2D is used here (not 3D) to stay consistent with `palm_width`, which is also 2D. MediaPipe's z values are noisy on back-of-hand views and would inflate the ratio artificially.

Both checks must pass. A finger that points in the right direction but barely moves (partially curled) is rejected by the length check; a finger that extends far but sideways is rejected by the direction check.

### Thumb detection (`is_thumb_open`)

The thumb cannot use the same upward-direction logic as the other fingers — it extends sideways. Instead, two 2D conditions are checked:

**1. Distance from index MCP**

```
tip_to_index_ratio = dist(thumb_TIP, index_MCP) / palm_width > 0.70
```

A closed thumb rests near the index MCP; an open thumb moves far from it.

**2. Lateral projection**

The outward direction is defined as `palm_center → thumb_MCP` (landmark 2). This vector reliably points toward the thumb side for both left and right hands without needing handedness information.

```
lateral_proj = dot(mcp_to_tip, outward_unit) / palm_width > 0.20
```

> **Why landmark 2 (MCP), not 1 (CMC)?**  
> CMC sits near the wrist, well below the palm center in screen coordinates. This biases the outward vector downward, making the dot product negative for an extended thumb. MCP sits at the same height as the palm, giving a reliable sideways direction.

Both conditions must pass simultaneously. A thumb resting over the palm fails the distance check; a thumb tucked downward fails the lateral check.

### Count stabilization (`CountStabilizer`)

Raw finger counts fluctuate frame-to-frame due to landmark jitter. A `deque` of the last `STABILIZE_FRAMES = 6` raw counts is kept, and the most common value (majority vote via `Counter.most_common`) is displayed. This gives ~26 ms average lag at 40 FPS with good flicker suppression.

```python
class CountStabilizer:
    def update(self, count: int) -> int: ...  # returns stabilized count
    def reset(self) -> None: ...              # called when no hand is detected
```

### Timestamp handling (`get_timestamp_ms`)

MediaPipe VIDEO mode requires a strictly increasing timestamp per frame. A single `_START_TIME = time.monotonic()` is recorded at import time; `get_timestamp_ms()` returns milliseconds elapsed since then. The timestamp is computed once per frame and passed to both `detect_for_video` and the debug logger to keep them in sync.

### Debug mode (`DebugLogger`, `draw_debug_overlay`)

Press `d` to toggle debug mode. While active:

- An overlay is drawn on the video frame showing each finger's `cos` and `len_ratio` values alongside their thresholds.
- A timestamped CSV file (`debug_YYYYMMDD_HHMMSS.csv`) is written to the project directory with one row per hand per frame. Columns include `{finger}_cos`, `{finger}_len`, `{finger}_ok` for each of the four fingers, plus `thumb_dist`, `thumb_lat`, and `thumb_ok`.

Each debug session creates a new file — no previous run is overwritten.

## Code structure

| Symbol | Type | Responsibility |
|--------|------|---------------|
| `get_timestamp_ms()` | function | Monotonic ms timestamp for MediaPipe |
| `_hand_up_unit_vector()` | function | Longitudinal axis of the hand (wrist→middle MCP) |
| `_palm_center()` | function | Average of landmarks 0, 5, 9, 13, 17 |
| `_palm_width()` | function | 2D distance between landmarks 5 and 17 |
| `is_finger_extended()` | function | Dual direction+length check for one finger |
| `is_thumb_open()` | function | Distance+lateral check for the thumb |
| `count_fingers()` | function | Sums all five finger checks for one hand |
| `CountStabilizer` | class | Sliding-window majority vote over raw counts |
| `DebugLogger` | class | Writes per-finger calibration values to CSV |
| `create_landmarker()` | function | Builds the MediaPipe HandLandmarker (VIDEO mode) |
| `draw_hand()` | function | Draws skeleton and landmark dots on frame |
| `draw_debug_overlay()` | function | Renders per-finger debug text on frame |
| `process_frame()` | function | Converts frame to RGB and calls MediaPipe |
| `run()` | function | Main webcam loop |
| `main()` | function | Opens camera, creates landmarker, calls `run()` |

## Running tests

No camera or model file required. Tests use synthetic landmark data.

```bash
pytest test_finger_counter.py -v
```

30 tests covering:
- `CountStabilizer` — majority vote, window expiry, reset
- Geometry — `_distance_2d`, `_palm_center`, `_hand_up_unit_vector`
- `is_finger_extended` — open/closed hands, direction-only failure, length-only failure, per-finger thresholds
- `is_thumb_open` — open/closed/degenerate
- `count_fingers` — full integration (5, 0, single finger)
- Debug helpers — value ranges, threshold assertions, key structure
