"""
air_calculator.py  –  Write math expressions in the air with your index finger.

Gestures
--------
• Index finger only raised  → Drawing mode (trace white strokes on canvas)
• All five fingers open      → Clear canvas
• Thumb only raised          → Calculate (segment → recognize → evaluate)

Press Q to quit the window.
"""

import ast
import math
import os
import sys
import time
import traceback

import cv2
import mediapipe as mp
import numpy as np

# ── Keras / TensorFlow ────────────────────────────────────────────────────────
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"          # suppress TF C++ logs
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# ═══════════════════════════════════════════════════════════════════════════════
#  Constants
# ═══════════════════════════════════════════════════════════════════════════════

MODEL_PATH   = os.path.join(os.path.dirname(__file__), "model.h5")
IMG_SIZE     = 28
NUM_CLASSES  = 14                           # 0-9 + + - * /
LABELS       = list("0123456789+-*/")       # index == class id
DRAW_COLOR   = (255, 255, 255)              # white strokes on canvas
DRAW_THICK   = 12
STATUS_H     = 150                          # pixels for bottom status bar
ALPHA        = 0.6                          # canvas blend weight
FONT         = cv2.FONT_HERSHEY_SIMPLEX
GREEN        = (0, 220, 60)
RED          = (0, 60, 220)                 # BGR
YELLOW       = (0, 220, 220)
WHITE        = (255, 255, 255)
DARK_GRAY    = (30, 30, 30)

# ═══════════════════════════════════════════════════════════════════════════════
#  1. MediaPipe setup
# ═══════════════════════════════════════════════════════════════════════════════

def setup_mediapipe():
    """Return (hands, mp_drawing, mp_drawing_styles, mp_hands)."""
    mp_hands         = mp.solutions.hands
    mp_drawing       = mp.solutions.drawing_utils
    mp_drawing_styles = mp.solutions.drawing_styles

    hands = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.7,
        min_tracking_confidence=0.6,
    )
    return hands, mp_drawing, mp_drawing_styles, mp_hands


# ═══════════════════════════════════════════════════════════════════════════════
#  2. Gesture detectors
# ═══════════════════════════════════════════════════════════════════════════════

def _finger_states(lm):
    """
    Return [thumb_up, index_up, middle_up, ring_up, pinky_up] as booleans.
    Landmark list comes from mediapipe (normalised 0-1 coords).
    """
    # Tips and PIP joints for fingers 1-4
    tips  = [4, 8, 12, 16, 20]
    pips  = [3, 6, 10, 14, 18]

    states = []

    # Thumb: compare tip x vs ip x (works for right hand facing camera)
    thumb_up = lm[4].x < lm[3].x          # tip left of IP = extended
    states.append(thumb_up)

    # Fingers 1-4: tip y < pip y means extended (y grows downward)
    for tip, pip in zip(tips[1:], pips[1:]):
        states.append(lm[tip].y < lm[pip].y)

    return states   # [thumb, index, middle, ring, pinky]


def is_drawing(lm) -> bool:
    """Only index finger is up → drawing mode."""
    s = _finger_states(lm)
    return s[1] and not s[0] and not s[2] and not s[3] and not s[4]


def is_clear(lm) -> bool:
    """All five fingers open → clear."""
    return all(_finger_states(lm))


def is_calculate(lm) -> bool:
    """Only thumb is up → calculate."""
    s = _finger_states(lm)
    return s[0] and not s[1] and not s[2] and not s[3] and not s[4]


# ═══════════════════════════════════════════════════════════════════════════════
#  3. Drawing helper
# ═══════════════════════════════════════════════════════════════════════════════

def draw_on_canvas(canvas, pt1, pt2):
    """Connect two fingertip positions with a thick white line on the canvas."""
    if pt1 is not None and pt2 is not None:
        cv2.line(canvas, pt1, pt2, DRAW_COLOR, DRAW_THICK)


# ═══════════════════════════════════════════════════════════════════════════════
#  4. Character segmentation
# ═══════════════════════════════════════════════════════════════════════════════

def segment_characters(canvas):
    """
    Find white blobs on the black canvas, sort left-to-right,
    crop + pad to square + resize to 28×28, normalise to [0,1].

    Returns list of (28,28) float32 arrays.
    """
    gray   = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, bw  = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)

    # Dilate slightly so nearby strokes of one symbol merge
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    bw     = cv2.dilate(bw, kernel, iterations=1)

    num_labels, labels_im, stats, _ = cv2.connectedComponentsWithStats(bw)

    segments = []
    for i in range(1, num_labels):                  # skip background (0)
        x, y, w, h, area = stats[i]
        if area < 200:                              # skip tiny noise
            continue
        crop = bw[y:y + h, x:x + w].astype(np.float32)

        # Pad to square
        side   = max(w, h)
        pad_w  = side - w
        pad_h  = side - h
        top    = pad_h // 2;    bottom = pad_h - top
        left   = pad_w // 2;    right  = pad_w - left
        crop   = cv2.copyMakeBorder(crop, top, bottom, left, right,
                                    cv2.BORDER_CONSTANT, value=0)

        crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE))
        crop = crop / 255.0
        segments.append((x, crop))                  # (x_offset, image)

    # Sort left to right
    segments.sort(key=lambda t: t[0])
    return [img for _, img in segments]


# ═══════════════════════════════════════════════════════════════════════════════
#  5. Expression recogniser
# ═══════════════════════════════════════════════════════════════════════════════

def recognize_expression(segments, model) -> str:
    """
    Run each 28×28 segment through the CNN, return concatenated label string.
    """
    if not segments:
        return ""

    batch = np.stack(segments, axis=0)[..., np.newaxis]   # (N,28,28,1)
    preds = model.predict(batch, verbose=0)               # (N,14)
    ids   = np.argmax(preds, axis=1)
    return "".join(LABELS[i] for i in ids)


# ═══════════════════════════════════════════════════════════════════════════════
#  6. Safe expression evaluator (AST-based, no eval())
# ═══════════════════════════════════════════════════════════════════════════════

_SAFE_NODES = (
    ast.Module, ast.Expr, ast.Expression,
    ast.BinOp, ast.UnaryOp,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.UAdd, ast.USub,
    ast.Constant,
    ast.Num,          # Python < 3.8 compatibility
)


def _safe_eval_node(node):
    """Recursively evaluate an AST node using only arithmetic operations."""
    if isinstance(node, ast.Module):
        return _safe_eval_node(node.body[0])
    if isinstance(node, ast.Expr):
        return _safe_eval_node(node.value)
    if isinstance(node, ast.Expression):
        return _safe_eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Num):          # Python < 3.8
        return node.n
    if isinstance(node, ast.BinOp):
        left  = _safe_eval_node(node.left)
        right = _safe_eval_node(node.right)
        if isinstance(node.op, ast.Add):      return left + right
        if isinstance(node.op, ast.Sub):      return left - right
        if isinstance(node.op, ast.Mult):     return left * right
        if isinstance(node.op, ast.Div):
            if right == 0:
                raise ZeroDivisionError("Division by zero")
            return left / right
        if isinstance(node.op, ast.FloorDiv): return left // right
        if isinstance(node.op, ast.Mod):      return left % right
        if isinstance(node.op, ast.Pow):      return left ** right
    if isinstance(node, ast.UnaryOp):
        val = _safe_eval_node(node.operand)
        if isinstance(node.op, ast.UAdd): return +val
        if isinstance(node.op, ast.USub): return -val
    raise ValueError(f"Unsupported node: {type(node).__name__}")


def evaluate_expression(expr: str) -> str:
    """
    Parse and evaluate expr safely.  Returns "= <result>" or an error string.
    """
    expr = expr.strip()
    if not expr:
        return "No expression"

    # Map CNN output chars to valid Python operators
    expr = expr.replace("x", "*").replace("X", "*")

    try:
        tree   = ast.parse(expr, mode="exec")
        result = _safe_eval_node(tree)

        # Format nicely
        if isinstance(result, float) and result.is_integer():
            result = int(result)
        return f"= {result}"
    except ZeroDivisionError:
        return "Error: ÷ 0"
    except Exception:
        return "Invalid expression"


# ═══════════════════════════════════════════════════════════════════════════════
#  7. CNN model  –  build / train / load
# ═══════════════════════════════════════════════════════════════════════════════

def _build_model() -> keras.Model:
    inp  = keras.Input(shape=(IMG_SIZE, IMG_SIZE, 1))
    x    = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(inp)
    x    = layers.MaxPooling2D()(x)
    x    = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x    = layers.MaxPooling2D()(x)
    x    = layers.Flatten()(x)
    x    = layers.Dense(128, activation="relu")(x)
    out  = layers.Dense(NUM_CLASSES, activation="softmax")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer="adam",
                  loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    return model


def _make_operator_sample(char: str, size: int = IMG_SIZE) -> np.ndarray:
    """
    Programmatically draw a single operator character on a 28×28 canvas
    with slight random offsets / scale to create training diversity.
    """
    img = np.zeros((size, size), dtype=np.uint8)
    cx, cy = size // 2, size // 2

    ox = np.random.randint(-3, 4)
    oy = np.random.randint(-3, 4)

    if char == "+":
        h = np.random.randint(8, 12)
        cv2.line(img, (cx + ox, cy - h + oy), (cx + ox, cy + h + oy), 255, 2)
        cv2.line(img, (cx - h + ox, cy + oy), (cx + h + ox, cy + oy), 255, 2)
    elif char == "-":
        h = np.random.randint(7, 11)
        cv2.line(img, (cx - h + ox, cy + oy), (cx + h + ox, cy + oy), 255, 2)
    elif char == "*":
        h = np.random.randint(6, 10)
        cv2.line(img, (cx - h + ox, cy - h + oy),
                      (cx + h + ox, cy + h + oy), 255, 2)
        cv2.line(img, (cx + h + ox, cy - h + oy),
                      (cx - h + ox, cy + h + oy), 255, 2)
        cv2.line(img, (cx - h + ox, cy + oy), (cx + h + ox, cy + oy), 255, 2)
    elif char == "/":
        h = np.random.randint(7, 11)
        cv2.line(img, (cx - h + ox, cy + h + oy),
                      (cx + h + ox, cy - h + oy), 255, 2)
    return img


def _generate_operator_data(n_per_class: int = 3000):
    """
    Generate synthetic 28×28 images for +  -  *  /  (class ids 10-13).
    Returns (X, y) numpy arrays.
    """
    ops   = list("+-*/")
    X_list, y_list = [], []
    for idx, op in enumerate(ops, start=10):
        for _ in range(n_per_class):
            img = _make_operator_sample(op)
            X_list.append(img)
            y_list.append(idx)
    X = np.array(X_list, dtype=np.float32)[..., np.newaxis] / 255.0
    y = np.array(y_list, dtype=np.int32)
    return X, y


def load_or_train_model() -> keras.Model:
    """
    If model.h5 exists load it; otherwise train from scratch and save it.
    """
    if os.path.exists(MODEL_PATH):
        print(f"[INFO] Loading existing model from {MODEL_PATH}")
        model = keras.models.load_model(MODEL_PATH)
        return model

    print("[INFO] No model.h5 found – training a new model …")

    # ── MNIST digits (classes 0-9) ────────────────────────────────────────────
    print("[INFO] Downloading / loading MNIST …")
    (x_train_d, y_train_d), (x_test_d, y_test_d) = keras.datasets.mnist.load_data()

    x_train_d = x_train_d[..., np.newaxis].astype(np.float32) / 255.0
    x_test_d  = x_test_d[..., np.newaxis].astype(np.float32) / 255.0
    y_train_d = y_train_d.astype(np.int32)
    y_test_d  = y_test_d.astype(np.int32)

    # ── Synthetic operators (classes 10-13) ──────────────────────────────────
    print("[INFO] Generating synthetic operator images …")
    x_ops, y_ops = _generate_operator_data(n_per_class=3000)
    x_ops_test, y_ops_test = _generate_operator_data(n_per_class=500)

    # ── Combine & shuffle ────────────────────────────────────────────────────
    X_train = np.concatenate([x_train_d, x_ops], axis=0)
    Y_train = np.concatenate([y_train_d, y_ops], axis=0)
    X_test  = np.concatenate([x_test_d,  x_ops_test], axis=0)
    Y_test  = np.concatenate([y_test_d,  y_ops_test], axis=0)

    perm = np.random.permutation(len(X_train))
    X_train, Y_train = X_train[perm], Y_train[perm]

    model = _build_model()
    model.summary()

    print("[INFO] Training …")
    model.fit(X_train, Y_train,
              epochs=10,
              batch_size=128,
              validation_data=(X_test, Y_test))

    model.save(MODEL_PATH)
    print(f"[INFO] Model saved to {MODEL_PATH}")
    return model


# ═══════════════════════════════════════════════════════════════════════════════
#  8. UI helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _put_text(frame, text, pos, scale=0.7, color=WHITE, thickness=2):
    cv2.putText(frame, text, pos, FONT, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, text, pos, FONT, scale, color,   thickness,     cv2.LINE_AA)


def _draw_status_bar(frame, h, w, expr: str, result: str):
    """Dark panel at the bottom of the frame."""
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - STATUS_H), (w, h), DARK_GRAY, -1)
    cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)

    # Expression string
    expr_display = "Expr: " + (expr if expr else "—")
    _put_text(frame, expr_display, (12, h - STATUS_H + 42), scale=0.75, color=YELLOW)

    # Result string
    is_error  = result.startswith("Invalid") or result.startswith("Error") \
                or result.startswith("No")
    res_color = RED if is_error else GREEN
    _put_text(frame, result, (12, h - STATUS_H + 100), scale=1.4,
              color=res_color, thickness=3)


def _draw_legend(frame):
    legends = [
        "Index only  : Draw",
        "All fingers : Clear",
        "Thumb only  : Calculate",
    ]
    base_x, base_y = 10, 40
    pad = 5
    lh  = 22
    box_h = len(legends) * lh + pad * 2
    box_w = 230

    overlay = frame.copy()
    cv2.rectangle(overlay, (base_x - pad, base_y - 18),
                  (base_x + box_w, base_y + box_h - 2), DARK_GRAY, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    for i, line in enumerate(legends):
        _put_text(frame, line, (base_x, base_y + i * lh), scale=0.52,
                  color=WHITE, thickness=1)


# ═══════════════════════════════════════════════════════════════════════════════
#  9. Main loop
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    # ── Load / train model ───────────────────────────────────────────────────
    try:
        model = load_or_train_model()
    except Exception:
        print("[ERROR] Model load/train failed:")
        traceback.print_exc()
        sys.exit(1)

    # ── MediaPipe ────────────────────────────────────────────────────────────
    hands, mp_drawing, mp_drawing_styles, mp_hands = setup_mediapipe()

    # ── Webcam ───────────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.  Check that a camera is connected.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ret, first_frame = cap.read()
    if not ret:
        print("[ERROR] Failed to read from webcam.")
        cap.release()
        sys.exit(1)

    h, w = first_frame.shape[:2]
    canvas  = np.zeros((h, w, 3), dtype=np.uint8)   # drawing canvas

    prev_pt     = None
    gesture_lbl = "—"
    expression  = ""
    result      = "Draw something then use thumb to calculate"

    fps_counter = 0
    fps_start   = time.time()
    fps_display = 0.0

    # Debounce for calculate/clear gestures
    last_action_time = 0.0
    DEBOUNCE_SEC     = 1.5

    print("[INFO] Window opened.  Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Frame grab failed – retrying …")
            continue

        frame = cv2.flip(frame, 1)   # mirror so it feels natural

        # FPS
        fps_counter += 1
        elapsed = time.time() - fps_start
        if elapsed >= 1.0:
            fps_display = fps_counter / elapsed
            fps_counter = 0
            fps_start   = time.time()

        # ── MediaPipe hand tracking ──────────────────────────────────────────
        rgb    = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result_mp = hands.process(rgb)

        current_gesture = "No hand"
        current_pt      = None

        if result_mp.multi_hand_landmarks:
            hand_lm = result_mp.multi_hand_landmarks[0]

            # Draw skeleton
            mp_drawing.draw_landmarks(
                frame, hand_lm,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing_styles.get_default_hand_landmarks_style(),
                mp_drawing_styles.get_default_hand_connections_style(),
            )

            lm = hand_lm.landmark

            # Fingertip pixel coords (landmark 8 = index tip)
            ix = int(lm[8].x * w)
            iy = int(lm[8].y * h)
            current_pt = (ix, iy)

            now = time.time()

            if is_drawing(lm):
                current_gesture = "Drawing"
                draw_on_canvas(canvas, prev_pt, current_pt)
                prev_pt = current_pt
            else:
                prev_pt = None   # break line when not drawing

                if is_clear(lm) and (now - last_action_time) > DEBOUNCE_SEC:
                    current_gesture   = "CLEAR"
                    canvas[:] = 0
                    expression        = ""
                    result            = "Canvas cleared"
                    last_action_time  = now

                elif is_calculate(lm) and (now - last_action_time) > DEBOUNCE_SEC:
                    current_gesture  = "CALCULATE"
                    last_action_time = now

                    segs = segment_characters(canvas)
                    if segs:
                        expression = recognize_expression(segs, model)
                        result     = evaluate_expression(expression)
                    else:
                        expression = ""
                        result     = "Nothing drawn"
                else:
                    if is_clear(lm):
                        current_gesture = "CLEAR (wait)"
                    elif is_calculate(lm):
                        current_gesture = "CALCULATE (wait)"
                    else:
                        current_gesture = "Idle"
        else:
            prev_pt = None

        # ── Blend drawing canvas onto frame ──────────────────────────────────
        blended = cv2.addWeighted(frame, 1.0, canvas, ALPHA, 0)

        # ── UI overlays ──────────────────────────────────────────────────────
        _draw_legend(blended)

        # Current gesture (top-left, below legend)
        _put_text(blended, f"Gesture: {current_gesture}",
                  (10, 130), scale=0.7, color=YELLOW)

        # FPS (top-right)
        fps_text = f"FPS: {fps_display:.1f}"
        tw, _  = cv2.getTextSize(fps_text, FONT, 0.65, 2)[0], None
        _put_text(blended, fps_text, (w - tw[0] - 14, 30),   # type: ignore[index]
                  scale=0.65, color=WHITE, thickness=1)

        # Status bar
        _draw_status_bar(blended, h, w, expression, result)

        # Window title hint
        cv2.setWindowTitle("Air Calculator — Press Q to quit",
                           "Air Calculator — Press Q to quit")
        cv2.imshow("Air Calculator — Press Q to quit", blended)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == ord("Q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    hands.close()
    print("[INFO] Goodbye!")


# ═══════════════════════════════════════════════════════════════════════════════
#  Entry point
# ═══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()


# ───────────────────────────────────────────────────────────────────────────────
# INSTALLATION & USAGE GUIDE
# ───────────────────────────────────────────────────────────────────────────────
#
# 1. Make sure Python 3.9 – 3.11 is installed (TensorFlow 2.13 requires this).
#
# 2. (Recommended) Create a virtual environment:
#       python -m venv .venv
#       .venv\Scripts\activate          # Windows PowerShell
#       source .venv/bin/activate       # macOS / Linux
#
# 3. Install all dependencies:
#       pip install -r requirements.txt
#
# 4. Run the application:
#       python air_calculator.py
#
#    On first run the app downloads MNIST (~12 MB) and trains the CNN for
#    ~10 epochs (takes 1-3 min on CPU, <30 s on GPU), then saves model.h5.
#    Every subsequent run skips training and loads model.h5 directly.
#
# 5. Gesture cheat-sheet (shown in the on-screen legend):
#       • Index finger only raised  → Draw strokes on the canvas
#       • All five fingers open     → Clear the canvas
#       • Thumb only raised         → Recognise & evaluate the expression
#
# 6. Press Q or close the window to quit.
#
# TROUBLESHOOTING
# ───────────────
# • "Cannot open webcam" – check your camera is connected and not used by
#   another app; change VideoCapture(0) to VideoCapture(1) if you have
#   multiple cameras.
# • Slow FPS on CPU – reduce cap resolution (e.g. 640×480) by editing the
#   cap.set() calls near the top of main().
# • Low recognition accuracy – write digits/operators larger and more clearly;
#   ensure good lighting so the hand skeleton tracks reliably.
# ───────────────────────────────────────────────────────────────────────────────
