from collections import deque

import cv2
import numpy as np


CANVAS_BG = (255, 255, 255)
INK_COLOR = (200, 0, 0)  # RGB 0,0,200 -> BGR 200,0,0
LINE_THICKNESS = 5
SMOOTHING_WINDOW = 7


class CanvasManager:
    """Manages air-writing strokes on a white canvas."""

    def __init__(self, width: int, height: int):
        self._width = width
        self._height = height
        self.canvas = np.full((height, width, 3), CANVAS_BG, dtype=np.uint8)
        self._strokes: list[list[tuple[int, int]]] = []
        self._current_stroke: list[tuple[int, int]] = []
        self._position_buffer: deque[tuple[int, int]] = deque(maxlen=SMOOTHING_WINDOW)
        self._drawing_active = False

    def start_stroke(self) -> None:
        if self._drawing_active:
            return
        self._drawing_active = True
        self._current_stroke = []
        self._position_buffer.clear()

    def add_point(self, point: tuple[int, int] | None) -> None:
        if not self._drawing_active or point is None:
            return

        self._position_buffer.append(point)
        if len(self._position_buffer) < SMOOTHING_WINDOW:
            return

        xs = sorted(p[0] for p in self._position_buffer)
        ys = sorted(p[1] for p in self._position_buffer)
        median_point = (xs[len(xs) // 2], ys[len(ys) // 2])

        if self._current_stroke and median_point == self._current_stroke[-1]:
            return

        self._current_stroke.append(median_point)
        self._redraw_canvas()

    def end_stroke(self) -> None:
        if not self._drawing_active:
            return

        if self._current_stroke:
            self._strokes.append(self._current_stroke.copy())

        self._current_stroke = []
        self._position_buffer.clear()
        self._drawing_active = False
        self._redraw_canvas()

    def clear(self) -> None:
        self._strokes.clear()
        self._current_stroke = []
        self._position_buffer.clear()
        self._drawing_active = False
        self.canvas[:] = CANVAS_BG

    def get_overlay(self, frame: np.ndarray) -> np.ndarray:
        result = frame.copy()
        ink_mask = ~np.all(self.canvas == CANVAS_BG, axis=2)
        result[ink_mask] = self.canvas[ink_mask]
        return result

    def _redraw_canvas(self) -> None:
        self.canvas[:] = CANVAS_BG
        for stroke in self._strokes:
            self._draw_stroke(stroke)
        self._draw_stroke(self._current_stroke)

    def _draw_stroke(self, stroke: list[tuple[int, int]]) -> None:
        if not stroke:
            return
        if len(stroke) == 1:
            cv2.circle(self.canvas, stroke[0], LINE_THICKNESS // 2 + 1, INK_COLOR, -1)
            return

        points = np.array(stroke, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(
            self.canvas,
            [points],
            isClosed=False,
            color=INK_COLOR,
            thickness=LINE_THICKNESS,
            lineType=cv2.LINE_AA,
        )
