"""Finger-snap detection from MediaPipe hand landmarks.

There are two ways to be detected.

Movie style (back of the hand to the camera): the thumb and fingertips are
hidden, so the sign is the middle finger dropping quickly from raised to folded
while the index finger stays up. A fist folds both, so it does not count.

Touch style (the camera can see the fingertips), two poses in quick succession:
  1. ready: thumb tip pressed against middle fingertip
  2. done:  middle finger has slid off the thumb and landed near the palm
"""

import math
from dataclasses import dataclass

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_BASE, MIDDLE_TIP = 0, 4, 8, 9, 12

# All distances are measured in "palm lengths" (wrist to middle knuckle), so
# they work at any distance from the camera. Press D in the app to see the
# live values if you need to tune them.
TOUCH_MAX = 0.35      # thumb-to-middle gap that counts as touching
RELEASE_MIN = 0.55    # gap that counts as released
LANDED_MAX = 1.20     # middle tip to wrist, once the finger has hit the palm
RAISED_MIN = 1.45     # movie style: middle tip to wrist before the snap
INDEX_UP_MIN = 1.45   # movie style: the index finger must stay this far up
SNAP_WINDOW = 0.45    # seconds allowed between touching and landing
COOLDOWN = 1.0        # seconds before the same hand can snap again
SAME_HAND_MAX = 2.5   # palm lengths a wrist may move between two frames
HAND_MEMORY = 0.5     # seconds to remember a hand that dropped out (motion blur)


def measure(points):
    """Return (gap, reach, palm) for 21 landmarks, in 2D or 3D."""
    palm = math.dist(points[WRIST], points[MIDDLE_BASE])
    if palm < 1e-6:
        return None
    gap = math.dist(points[THUMB_TIP], points[MIDDLE_TIP]) / palm
    reach = math.dist(points[MIDDLE_TIP], points[WRIST]) / palm
    return gap, reach, palm


def index_reach(points):
    """Index tip to wrist, in palm lengths."""
    palm = math.dist(points[WRIST], points[MIDDLE_BASE])
    return math.dist(points[INDEX_TIP], points[WRIST]) / palm


@dataclass
class _Hand:
    wrist: tuple
    seen: float
    touched: float = -math.inf
    raised: float = -math.inf
    fired: float = -math.inf


class SnapDetector:
    def __init__(self):
        self._hands = []

    def update(self, hands, now, shapes=None):
        """Take every hand in the frame; return wrist positions that snapped.

        hands are pixel positions. shapes, if given, are the matching 3D hand
        landmarks: finger distances measured on those hold up when the hand is
        turned or tilted away from the camera.
        """
        self._hands = [h for h in self._hands if now - h.seen <= HAND_MEMORY]
        unmatched = list(self._hands)
        snaps = []

        for points, shape in zip(hands, shapes or hands):
            values, on_screen = measure(shape), measure(points)
            if values is None or on_screen is None:
                continue
            gap, reach, _ = values
            palm = on_screen[2]
            wrist = points[WRIST]

            state = min(unmatched, key=lambda h: math.dist(h.wrist, wrist), default=None)
            if state and math.dist(state.wrist, wrist) <= SAME_HAND_MAX * palm:
                unmatched.remove(state)
            else:
                state = _Hand(wrist, now)
                self._hands.append(state)
            state.wrist, state.seen = wrist, now

            index_up = index_reach(shape) >= INDEX_UP_MIN
            if gap <= TOUCH_MAX:
                state.touched = now
            if reach >= RAISED_MIN and index_up:
                state.raised = now

            landed = reach <= LANDED_MAX
            touch_snap = (landed and gap >= RELEASE_MIN
                          and now - state.touched <= SNAP_WINDOW)
            movie_snap = landed and index_up and now - state.raised <= SNAP_WINDOW
            if (touch_snap or movie_snap) and now - state.fired >= COOLDOWN:
                state.fired = now
                state.touched = state.raised = -math.inf
                snaps.append(wrist)

        return snaps
