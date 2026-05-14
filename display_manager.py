import cv2
import numpy as np


FONT = cv2.FONT_HERSHEY_SIMPLEX
BOTTOM_PANEL_HEIGHT = 220


class DisplayManager:
    """Draws HUD, mode indicator, countdown, results, and segment preview."""

    def render(
        self,
        frame: np.ndarray,
        gesture: str,
        expression: str,
        result: str,
        fps: float,
        fingertip: tuple[int, int] | None = None,
        drawing_mode: bool = False,
        countdown: int = 0,
        segment_preview: list[dict[str, object]] | None = None,
    ) -> np.ndarray:
        output = frame.copy()
        height, width = output.shape[:2]

        cv2.putText(output, f"Gesture: {gesture}", (20, 35), FONT, 0.9, (40, 40, 40), 2, cv2.LINE_AA)
        fps_text = f"FPS: {fps:.1f}"
        fps_size, _ = cv2.getTextSize(fps_text, FONT, 0.8, 2)
        cv2.putText(output, fps_text, (width - fps_size[0] - 20, 35), FONT, 0.8, (40, 40, 40), 2, cv2.LINE_AA)

        if fingertip is not None:
            if drawing_mode:
                cv2.circle(output, fingertip, 20, (0, 255, 0), 3)
            else:
                cv2.circle(output, fingertip, 6, (160, 160, 160), -1)

        if countdown > 0:
            countdown_text = str(countdown)
            text_size, _ = cv2.getTextSize(countdown_text, FONT, 5.5, 10)
            text_x = (width - text_size[0]) // 2
            text_y = (height - BOTTOM_PANEL_HEIGHT) // 2 + text_size[1] // 2
            cv2.putText(output, countdown_text, (text_x, text_y), FONT, 5.5, (240, 240, 240), 14, cv2.LINE_AA)
            cv2.putText(output, countdown_text, (text_x, text_y), FONT, 5.5, (20, 20, 20), 10, cv2.LINE_AA)
            cv2.putText(
                output,
                "Move hand away before recognition",
                (max(20, width // 2 - 260), text_y + 55),
                FONT,
                0.9,
                (20, 20, 20),
                2,
                cv2.LINE_AA,
            )

        panel_top = height - BOTTOM_PANEL_HEIGHT
        cv2.rectangle(output, (0, panel_top), (width, height), (245, 245, 245), -1)
        cv2.line(output, (0, panel_top), (width, panel_top), (180, 180, 180), 2)

        cv2.putText(output, f"Expr: {expression or '-'}", (20, panel_top + 38), FONT, 0.95, (20, 20, 20), 2, cv2.LINE_AA)
        is_error = (
            result.startswith("Invalid")
            or result.startswith("Error")
            or result.strip().lower() == "division by zero"
        )
        result_color = (0, 0, 220) if is_error else (0, 140, 0)
        cv2.putText(output, f"Result: {result or '-'}", (20, panel_top + 78), FONT, 0.95, result_color, 2, cv2.LINE_AA)

        preview_items = segment_preview or []
        preview_x = 20
        preview_y = panel_top + 105
        for item in preview_items:
            if preview_x + 80 > width - 20:
                break
            segment = item["image"]
            label = str(item["label"])
            tile = cv2.resize(segment, (80, 80), interpolation=cv2.INTER_NEAREST)
            tile_bgr = cv2.cvtColor(tile, cv2.COLOR_GRAY2BGR)
            output[preview_y:preview_y + 80, preview_x:preview_x + 80] = tile_bgr
            cv2.rectangle(output, (preview_x, preview_y), (preview_x + 80, preview_y + 80), (80, 80, 80), 1)
            cv2.putText(output, label, (preview_x + 28, preview_y + 105), FONT, 0.85, (20, 20, 20), 2, cv2.LINE_AA)
            preview_x += 100

        return output
