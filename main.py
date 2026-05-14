import sys
import time

import cv2

from canvas_manager import CanvasManager
from character_recognizer import CharacterRecognizer
from display_manager import DisplayManager
from expression_evaluator import ExpressionEvaluator
from gesture_detector import GestureDetector
from hand_tracker import HandTracker


WINDOW_TITLE = "Air Calculator - Press Q to quit"
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
CALCULATE_DELAY_SECONDS = 2.0


def _normalize_result(raw_result: str) -> str:
    normalized = raw_result.strip()
    if normalized.startswith("="):
        return normalized[1:].strip()
    if "division by zero" in normalized.lower():
        return "division by zero"
    return normalized


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Webcam not found. Check the connection and try again.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)

    ret, first_frame = cap.read()
    if not ret:
        print("[ERROR] Could not read from webcam.")
        cap.release()
        sys.exit(1)

    frame_height, frame_width = first_frame.shape[:2]
    tracker = HandTracker()
    gestures = GestureDetector()
    canvas = CanvasManager(frame_width, frame_height)
    recognizer = CharacterRecognizer()
    evaluator = ExpressionEvaluator()
    display = DisplayManager()

    expression = ""
    result = ""
    gesture_name = "No hand"
    fingertip = None
    fps = 0.0
    fps_start = time.time()
    fps_frames = 0

    drawing_mode = False
    countdown_active = False
    countdown_end = 0.0
    preview_items: list[dict[str, object]] = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            frame = cv2.flip(frame, 1)
            landmarks = tracker.process(frame)
            fingertip = None
            current_drawing = False

            fps_frames += 1
            elapsed = time.time() - fps_start
            if elapsed >= 1.0:
                fps = fps_frames / elapsed
                fps_frames = 0
                fps_start = time.time()

            if landmarks:
                fingertip = tracker.get_fingertip(landmarks, frame_width, frame_height)
                current_drawing = gestures.is_drawing(landmarks, frame_width, frame_height)

                if current_drawing and not countdown_active:
                    gesture_name = "Drawing"
                    if not drawing_mode:
                        canvas.start_stroke()
                    canvas.add_point(fingertip)
                else:
                    if drawing_mode:
                        canvas.end_stroke()

                    if gestures.is_clear(landmarks, frame_width, frame_height):
                        canvas.clear()
                        expression = ""
                        result = ""
                        preview_items = []
                        countdown_active = False
                        gesture_name = "Clear"
                    elif gestures.is_calculate(landmarks, frame_width, frame_height) and not countdown_active:
                        countdown_active = True
                        countdown_end = time.monotonic() + CALCULATE_DELAY_SECONDS
                        gesture_name = "Calculate"
                    elif countdown_active:
                        gesture_name = "Countdown"
                    else:
                        gesture_name = "Idle"
            else:
                if drawing_mode:
                    canvas.end_stroke()
                gesture_name = "No hand" if not countdown_active else "Countdown"

            drawing_mode = current_drawing and not countdown_active

            if countdown_active:
                remaining = countdown_end - time.monotonic()
                if remaining <= 0:
                    countdown_active = False
                    segments = recognizer.segment(canvas.canvas)
                    expression, preview_items = recognizer.recognize(segments)
                    result = _normalize_result(evaluator.evaluate(expression)) if expression else "Invalid expression"
                    gesture_name = "Recognized"

            countdown_value = 0
            if countdown_active:
                countdown_value = max(1, int((countdown_end - time.monotonic()) + 0.999))

            blended = canvas.get_overlay(frame)
            display_frame = display.render(
                blended,
                gesture=gesture_name,
                expression=expression,
                result=result,
                fps=fps,
                fingertip=fingertip,
                drawing_mode=drawing_mode,
                countdown=countdown_value,
                segment_preview=preview_items,
            )

            cv2.imshow(WINDOW_TITLE, display_frame)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.close()


if __name__ == "__main__":
    main()
