CONFIRM_FRAMES = 15


class GestureDetector:
    """Recognizes drawing, clear, and calculate gestures from hand landmarks."""

    def __init__(self):
        self._clear_count = 0
        self._calculate_count = 0

    def _finger_states(self, landmarks) -> list[bool]:
        thumb_tip = landmarks[4]
        thumb_ip = landmarks[3]
        thumb_up = thumb_tip.x < thumb_ip.x

        states = [thumb_up]
        finger_pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
        for tip_index, pip_index in finger_pairs:
            states.append(landmarks[tip_index].y < landmarks[pip_index].y)
        return states

    def is_drawing(self, landmarks, w: int, h: int) -> bool:
        del w, h
        thumb_up, index_up, middle_up, ring_up, pinky_up = self._finger_states(landmarks)
        return index_up and not middle_up and not ring_up and not pinky_up and not thumb_up

    def is_clear(self, landmarks, w: int, h: int) -> bool:
        del w, h
        matched = all(self._finger_states(landmarks))
        if matched:
            self._clear_count += 1
        else:
            self._clear_count = 0
        return self._clear_count == CONFIRM_FRAMES

    def is_calculate(self, landmarks, w: int, h: int) -> bool:
        del w, h
        thumb_up, index_up, middle_up, ring_up, pinky_up = self._finger_states(landmarks)
        matched = thumb_up and not index_up and not middle_up and not ring_up and not pinky_up
        if matched:
            self._calculate_count += 1
        else:
            self._calculate_count = 0
        return self._calculate_count == CONFIRM_FRAMES

