import os

import cv2
import numpy as np

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
try:
    import tensorflow as tf
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "TensorFlow is not installed for this Python interpreter. "
        "Use the project's virtual environment interpreter instead: "
        ".\\.venv\\Scripts\\python.exe main.py"
    ) from exc


LABELS = list("0123456789+-*/")
IMG_SIZE = 28
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "model.h5")
SEGMENT_PADDING = 4
MIN_COMPONENT_AREA = 40


class CharacterRecognizer:
    """Segments written characters and predicts them with the CNN."""

    def __init__(self):
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}.\n"
                "Run python model/train_model.py first to train and save it."
            )
        self._model = tf.keras.models.load_model(MODEL_PATH)

    def segment(self, canvas: np.ndarray) -> list[np.ndarray]:
        gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, bw = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)

        num_labels, _, stats, _ = cv2.connectedComponentsWithStats(bw)
        components: list[tuple[int, np.ndarray]] = []

        height, width = bw.shape[:2]
        for component_index in range(1, num_labels):
            x, y, w, h, area = stats[component_index]
            if area < MIN_COMPONENT_AREA:
                continue

            x0 = max(0, x - SEGMENT_PADDING)
            y0 = max(0, y - SEGMENT_PADDING)
            x1 = min(width, x + w + SEGMENT_PADDING)
            y1 = min(height, y + h + SEGMENT_PADDING)
            crop = bw[y0:y1, x0:x1]

            square_side = max(crop.shape[:2])
            pad_y = square_side - crop.shape[0]
            pad_x = square_side - crop.shape[1]
            crop = cv2.copyMakeBorder(
                crop,
                pad_y // 2,
                pad_y - pad_y // 2,
                pad_x // 2,
                pad_x - pad_x // 2,
                cv2.BORDER_CONSTANT,
                value=0,
            )
            crop = cv2.resize(crop, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
            crop = cv2.dilate(crop, np.ones((2, 2), dtype=np.uint8), iterations=1)
            crop = crop.astype(np.float32) / 255.0
            components.append((x0, crop))

        components.sort(key=lambda item: item[0])
        return [crop for _, crop in components]

    def recognize(self, segments: list[np.ndarray]) -> tuple[str, list[dict[str, object]]]:
        if not segments:
            print("[CharRec] No segments found.", flush=True)
            return "", []

        batch = np.stack(segments)[..., np.newaxis]
        predictions = self._model.predict(batch, verbose=0)
        indices = predictions.argmax(axis=1)

        labels: list[str] = []
        preview_items: list[dict[str, object]] = []
        for segment_index, (class_index, scores, segment) in enumerate(zip(indices, predictions, segments)):
            label = LABELS[class_index]
            confidence = float(scores[class_index])
            print(
                f"[CharRec] SEGMENT {segment_index} PREDICTED {repr(label)} CONFIDENCE {confidence:.2f}",
                flush=True,
            )
            labels.append(label)
            preview_items.append(
                {
                    "image": (segment * 255).astype(np.uint8),
                    "label": label,
                    "confidence": confidence,
                }
            )

        expression = "".join(labels)
        print(f"[CharRec] FULL EXPRESSION: {repr(expression)}", flush=True)
        return expression, preview_items
