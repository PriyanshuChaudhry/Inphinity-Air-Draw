"""
Inphinity Air Draw — Real-Time Air Drawing with Hand Gestures
=============================================================
Uses OpenCV + MediaPipe Hands (Task API) to let you draw in the air
with your index finger.  Raise additional fingers to pause drawing,
pick colours from the on-screen palette, or clear the canvas.

Controls
--------
• Index finger only  → draw
• Multiple fingers up → stop drawing (move without a trail)
• Hover over colour buttons at the top to switch colours
• Hover over "CLEAR" to erase the canvas
• Press 'q' or ESC to quit
"""

# ──────────────────────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────────────────────
import os
import time
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision

# ──────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────
CANVAS_WIDTH  = 1280
CANVAS_HEIGHT = 720

# Path to the hand_landmarker.task model (same directory as this script)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")

# Colour palette (BGR format for OpenCV)
COLOURS = {
    "Red":    (0,   0,   255),
    "Green":  (0,   200, 0),
    "Blue":   (255, 128, 0),
    "Yellow": (0,   230, 255),
    "White":  (255, 255, 255),
}

# Button geometry
BUTTON_HEIGHT = 60
BUTTON_GAP    = 10
BUTTON_Y      = 10

# Drawing settings
LINE_THICKNESS   = 4
SMOOTHING_FACTOR = 0.45   # 0 = no smoothing, 1 = maximum lag

# MediaPipe hand landmark indices
TIP_IDS = [8, 12, 16, 20]       # index, middle, ring, pinky tips
PIP_IDS = [6, 10, 14, 18]       # corresponding PIP joints
THUMB_TIP = 4
THUMB_IP  = 3


# ──────────────────────────────────────────────────────────────
# Helper: smoothed point (exponential moving average)
# ──────────────────────────────────────────────────────────────
def smooth_point(prev, curr, alpha=SMOOTHING_FACTOR):
    """Return an interpolated point between *prev* and *curr*."""
    if prev is None:
        return curr
    sx = int(prev[0] * alpha + curr[0] * (1 - alpha))
    sy = int(prev[1] * alpha + curr[1] * (1 - alpha))
    return (sx, sy)


# ──────────────────────────────────────────────────────────────
# Helper: count raised fingers
# ──────────────────────────────────────────────────────────────
def fingers_up(landmarks):
    """
    Return a list of booleans indicating which fingers are raised.
    Order: [thumb, index, middle, ring, pinky]

    *landmarks* is a list of NormalizedLandmark objects from the
    new MediaPipe Tasks API (hand_landmarks[0]).
    """
    raised = []

    # Thumb: compare x of tip vs IP (works for right hand in mirrored view)
    raised.append(landmarks[THUMB_TIP].x < landmarks[THUMB_IP].x)

    # Other four fingers: tip above PIP means raised (lower y = higher)
    for tip, pip_ in zip(TIP_IDS, PIP_IDS):
        raised.append(landmarks[tip].y < landmarks[pip_].y)

    return raised


# ──────────────────────────────────────────────────────────────
# Helper: draw hand skeleton on frame
# ──────────────────────────────────────────────────────────────
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),           # thumb
    (0,5),(5,6),(6,7),(7,8),           # index
    (5,9),(9,10),(10,11),(11,12),      # middle
    (9,13),(13,14),(14,15),(15,16),    # ring
    (13,17),(17,18),(18,19),(19,20),   # pinky
    (0,17),                             # palm
]

def draw_hand_skeleton(frame, landmarks, w, h):
    """Draw landmarks and connections on the frame."""
    points = []
    for lm in landmarks:
        px, py = int(lm.x * w), int(lm.y * h)
        points.append((px, py))
        cv2.circle(frame, (px, py), 3, (200, 200, 200), -1, cv2.LINE_AA)

    for c1, c2 in HAND_CONNECTIONS:
        cv2.line(frame, points[c1], points[c2],
                 (150, 150, 150), 1, cv2.LINE_AA)


# ──────────────────────────────────────────────────────────────
# UI: build and draw colour palette & clear button
# ──────────────────────────────────────────────────────────────
def build_buttons(frame_width):
    """
    Pre-compute button rectangles so we only do the maths once.
    Returns a list of dicts: {name, colour, x1, y1, x2, y2}
    """
    names = list(COLOURS.keys()) + ["CLEAR"]
    count = len(names)
    btn_w = (frame_width - BUTTON_GAP * (count + 1)) // count
    buttons = []
    for i, name in enumerate(names):
        x1 = BUTTON_GAP + i * (btn_w + BUTTON_GAP)
        x2 = x1 + btn_w
        y1 = BUTTON_Y
        y2 = BUTTON_Y + BUTTON_HEIGHT
        colour = COLOURS.get(name, (100, 100, 100))
        buttons.append(dict(name=name, colour=colour,
                            x1=x1, y1=y1, x2=x2, y2=y2))
    return buttons


def draw_buttons(frame, buttons, active_colour_name):
    """Render palette buttons onto *frame*."""
    for btn in buttons:
        # Fill
        cv2.rectangle(frame, (btn["x1"], btn["y1"]),
                       (btn["x2"], btn["y2"]), btn["colour"], -1)
        # Highlight active colour
        if btn["name"] == active_colour_name:
            border_clr, thickness = (255, 255, 255), 3
        else:
            border_clr, thickness = (60, 60, 60), 1
        cv2.rectangle(frame, (btn["x1"], btn["y1"]),
                       (btn["x2"], btn["y2"]), border_clr, thickness)
        # Label
        text = btn["name"]
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.55
        txt_sz, _ = cv2.getTextSize(text, font, scale, 2)
        tx = btn["x1"] + (btn["x2"] - btn["x1"] - txt_sz[0]) // 2
        ty = btn["y1"] + (btn["y2"] - btn["y1"] + txt_sz[1]) // 2
        # Shadow for readability
        cv2.putText(frame, text, (tx + 1, ty + 1), font, scale,
                    (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(frame, text, (tx, ty), font, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)


def check_button_hit(x, y, buttons):
    """Return the button name if (x, y) is inside any button, else None."""
    for btn in buttons:
        if btn["x1"] <= x <= btn["x2"] and btn["y1"] <= y <= btn["y2"]:
            return btn["name"]
    return None


# ──────────────────────────────────────────────────────────────
# Main application loop
# ──────────────────────────────────────────────────────────────
def main():
    # --- Check model file ---
    if not os.path.isfile(MODEL_PATH):
        print(f"[ERROR] Model file not found: {MODEL_PATH}")
        print("Download it with:")
        print("  python -c \"import urllib.request; "
              "urllib.request.urlretrieve("
              "'https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/latest/"
              "hand_landmarker.task', 'hand_landmarker.task')\"")
        return

    # --- Webcam ---
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CANVAS_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CANVAS_HEIGHT)

    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check your camera connection.")
        return

    # Actual resolution (may differ from requested)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # --- MediaPipe Hand Landmarker (Tasks API) ---
    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = vision.HandLandmarker
    HandLandmarkerOptions = vision.HandLandmarkerOptions
    VisionRunningMode = vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )

    landmarker = HandLandmarker.create_from_options(options)

    # --- State ---
    strokes        = []          # list of (colour_bgr, [(x,y), ...])
    current_points = []          # points in the stroke being drawn
    active_colour  = "Blue"      # default colour name
    prev_point     = None        # for smoothing
    drawing        = False       # whether we are currently putting down ink

    buttons = build_buttons(w)

    # FPS tracking
    fps        = 0
    frame_cnt  = 0
    fps_timer  = time.time()
    timestamp  = 0              # monotonic timestamp for MediaPipe

    print("Inphinity Air Draw is running — press 'q' or ESC to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame grab failed — retrying…")
            continue

        # Mirror the frame so movements feel natural
        frame = cv2.flip(frame, 1)

        # Convert BGR → RGB for MediaPipe
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # Detect hand landmarks
        timestamp += 33   # ~30 fps increment (must be monotonically increasing)
        result = landmarker.detect_for_video(mp_image, timestamp)

        # ── Finger detection ──────────────────────────────────
        index_pos = None
        is_drawing_gesture = False

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]   # first hand

            # Draw skeleton
            draw_hand_skeleton(frame, landmarks, w, h)

            raised = fingers_up(landmarks)
            # Index finger tip position in pixel coords
            ix = int(landmarks[8].x * w)
            iy = int(landmarks[8].y * h)
            index_pos = (ix, iy)

            # Drawing gesture = ONLY index finger up (thumb ignored)
            # raised = [thumb, index, middle, ring, pinky]
            if raised[1] and not any(raised[2:]):
                is_drawing_gesture = True

        # ── Button interaction ────────────────────────────────
        if index_pos is not None:
            hit = check_button_hit(index_pos[0], index_pos[1], buttons)
            if hit is not None:
                is_drawing_gesture = False   # never draw inside button area
                if hit == "CLEAR":
                    strokes.clear()
                    current_points.clear()
                    prev_point = None
                else:
                    # Finish current stroke before switching colour
                    if current_points:
                        strokes.append((COLOURS[active_colour],
                                        list(current_points)))
                        current_points.clear()
                    active_colour = hit
                    prev_point = None

        # ── Drawing logic ─────────────────────────────────────
        if is_drawing_gesture and index_pos is not None:
            smoothed = smooth_point(prev_point, index_pos)
            prev_point = smoothed

            if not drawing:
                drawing = True
                current_points = [smoothed]
            else:
                current_points.append(smoothed)
        else:
            # Pen lifted — save current stroke if any
            if drawing and current_points:
                strokes.append((COLOURS[active_colour],
                                list(current_points)))
                current_points.clear()
            drawing = False
            prev_point = None

        # ── Render strokes ────────────────────────────────────
        for colour, pts in strokes:
            if len(pts) < 2:
                continue
            for i in range(1, len(pts)):
                cv2.line(frame, pts[i - 1], pts[i], colour,
                         LINE_THICKNESS, cv2.LINE_AA)

        # Current (in-progress) stroke
        if len(current_points) >= 2:
            clr = COLOURS[active_colour]
            for i in range(1, len(current_points)):
                cv2.line(frame, current_points[i - 1], current_points[i],
                         clr, LINE_THICKNESS, cv2.LINE_AA)

        # ── Cursor indicator ──────────────────────────────────
        if index_pos is not None:
            ring_clr = COLOURS[active_colour]
            cv2.circle(frame, index_pos, 12, ring_clr, 2, cv2.LINE_AA)
            if is_drawing_gesture:
                cv2.circle(frame, index_pos, 4, ring_clr, -1, cv2.LINE_AA)

        # ── UI overlay ────────────────────────────────────────
        draw_buttons(frame, buttons, active_colour)

        # FPS counter
        frame_cnt += 1
        elapsed = time.time() - fps_timer
        if elapsed >= 1.0:
            fps = frame_cnt / elapsed
            frame_cnt = 0
            fps_timer = time.time()
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 128), 2,
                    cv2.LINE_AA)

        # Drawing mode indicator
        status = "DRAWING" if drawing else "MOVE"
        cv2.putText(frame, f"Mode: {status}", (w - 200, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1,
                    cv2.LINE_AA)

        # ── Display ───────────────────────────────────────────
        cv2.imshow("Inphinity Air Draw", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:   # q or ESC
            break

    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()
    print("Bye!")


if __name__ == "__main__":
    main()
