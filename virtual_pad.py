import time
from dataclasses import dataclass

import cv2


BUTTON_WIDTH = 80
BUTTON_HEIGHT = 70
BUTTON_GAP = 6
GRID_START_X = 340
GRID_START_Y = 100
BUTTON_COLOR = (40, 40, 80)
TEXT_COLOR = (255, 255, 255)
HOVER_COLOR = (70, 70, 120)
FLASH_COLOR = (255, 255, 255)
PROGRESS_COLOR = (0, 255, 0)
FONT_SCALE = 1.2
FONT_THICKNESS = 2
DWELL_SECONDS = 1.0
FLASH_SECONDS = 0.2
INSTRUCTION_TEXT = "hover 1 sec to press"


@dataclass
class Button:
    label: str
    display: str
    x: int
    y: int
    width: int
    height: int

    def contains(self, point: tuple[int, int] | None) -> bool:
        if point is None:
            return False
        px, py = point
        return self.x <= px <= self.x + self.width and self.y <= py <= self.y + self.height


class VirtualPad:
    def __init__(self) -> None:
        self.buttons = self._build_buttons()
        self.hovered_label: str | None = None
        self.hover_start_time: float | None = None
        self.flash_until: dict[str, float] = {}

    def _build_buttons(self) -> list[Button]:
        labels = [
            ["7", "8", "9", "+"],
            ["4", "5", "6", "-"],
            ["1", "2", "3", "x"],
            ["0", ".", "=", "\u00f7"],
        ]

        buttons: list[Button] = []
        for row_index, row in enumerate(labels):
            y = GRID_START_Y + row_index * (BUTTON_HEIGHT + BUTTON_GAP)
            for col_index, label in enumerate(row):
                x = GRID_START_X + col_index * (BUTTON_WIDTH + BUTTON_GAP)
                buttons.append(Button(label=label, display=label, x=x, y=y, width=BUTTON_WIDTH, height=BUTTON_HEIGHT))

        clear_y = GRID_START_Y + 4 * (BUTTON_HEIGHT + BUTTON_GAP)
        clear_width = BUTTON_WIDTH * 4 + BUTTON_GAP * 3
        buttons.append(Button(label="CLEAR", display="CLEAR", x=GRID_START_X, y=clear_y, width=clear_width, height=BUTTON_HEIGHT))
        return buttons

    def update_hover(self, fingertip: tuple[int, int] | None, now: float | None = None) -> str | None:
        current_time = time.monotonic() if now is None else now
        hovered_button = next((button for button in self.buttons if button.contains(fingertip)), None)

        if hovered_button is None:
            self.hovered_label = None
            self.hover_start_time = None
            return None

        if hovered_button.label != self.hovered_label:
            self.hovered_label = hovered_button.label
            self.hover_start_time = current_time
            return None

        if self.hover_start_time is None:
            self.hover_start_time = current_time
            return None

        if current_time - self.hover_start_time >= DWELL_SECONDS:
            self.flash_until[hovered_button.label] = current_time + FLASH_SECONDS
            self.hover_start_time = None
            self.hovered_label = None
            return hovered_button.label

        return None

    def draw(self, frame, now: float | None = None) -> None:
        current_time = time.monotonic() if now is None else now

        cv2.putText(
            frame,
            INSTRUCTION_TEXT,
            (GRID_START_X, GRID_START_Y - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            TEXT_COLOR,
            2,
            cv2.LINE_AA,
        )

        expired = [label for label, end_time in self.flash_until.items() if end_time <= current_time]
        for label in expired:
            del self.flash_until[label]

        for button in self.buttons:
            color = BUTTON_COLOR
            if button.label == self.hovered_label:
                color = HOVER_COLOR
            if button.label in self.flash_until:
                color = FLASH_COLOR

            cv2.rectangle(
                frame,
                (button.x, button.y),
                (button.x + button.width, button.y + button.height),
                color,
                -1,
            )

            text_size, _ = cv2.getTextSize(button.display, cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, FONT_THICKNESS)
            text_x = button.x + (button.width - text_size[0]) // 2
            text_y = button.y + (button.height + text_size[1]) // 2
            text_color = (0, 0, 0) if button.label in self.flash_until else TEXT_COLOR
            cv2.putText(
                frame,
                button.display,
                (text_x, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                FONT_SCALE,
                text_color,
                FONT_THICKNESS,
                cv2.LINE_AA,
            )

            if button.label == self.hovered_label and self.hover_start_time is not None:
                progress = min((current_time - self.hover_start_time) / DWELL_SECONDS, 1.0)
                progress_width = int(button.width * progress)
                bar_top = button.y + button.height - 8
                cv2.rectangle(
                    frame,
                    (button.x, bar_top),
                    (button.x + progress_width, button.y + button.height),
                    PROGRESS_COLOR,
                    -1,
                )
