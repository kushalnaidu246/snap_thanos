"""Keep a stable identity for each person, and decide whose hand snapped."""

import math
from dataclasses import dataclass

MATCH_MAX = 0.20        # of frame width: how far a person can move between frames
FORGET_VISIBLE = 1.0    # seconds an unseen visible person is remembered
FORGET_VANISHED = 10.0  # vanished people are remembered longer, so they stay gone
OWNER_MAX = 0.08        # of frame width: minimum hand-to-body-wrist tolerance
DUPLICATE_MAX = 0.35    # of shoulder width: two bodies this close are one person


@dataclass
class Detection:
    center: tuple
    wrists: list          # the two body-pose wrist positions
    shoulder_width: float
    mask: object = None   # float HxW array, 0..1
    points: list = None    # all body-pose points, in pixels
    visibility: list = None


@dataclass
class Person:
    id: int
    detection: Detection
    seen: float
    vanished: bool = False
    progress: float = 0.0  # 0 = fully visible, 1 = fully gone
    anchor: tuple = None   # body box at the moment of the snap
    silhouette: object = None


def remove_duplicates(detections):
    """The body model can report one person twice; keep the first of each.

    A duplicate would count as a second, still-visible person and stop the
    vanished one from being erased.
    """
    unique = []
    for d in detections:
        if all(math.dist(d.center, u.center)
               > DUPLICATE_MAX * max(d.shoulder_width, u.shoulder_width) for u in unique):
            unique.append(d)
    return unique


class PeopleTracker:
    def __init__(self, frame_width):
        self.frame_width = frame_width
        self.people = []
        self._next_id = 1
        self.clean = 0.0  # fade to the empty background once everyone is gone

    def update(self, detections, now):
        self.people = [
            p for p in self.people
            if now - p.seen <= (FORGET_VANISHED if p.vanished else FORGET_VISIBLE)
        ]
        detections = remove_duplicates(detections)
        # With one known person and one body, they are the same, however far apart.
        limit = MATCH_MAX * self.frame_width
        if len(self.people) == 1 and len(detections) == 1:
            limit = math.inf
        # Closest pairs are matched first.
        pairs = sorted(
            (
                (math.dist(p.detection.center, d.center), pi, di)
                for pi, p in enumerate(self.people)
                for di, d in enumerate(detections)
            ),
        )
        used_people, used_detections = set(), set()
        for distance, pi, di in pairs:
            if distance > limit:
                break
            if pi in used_people or di in used_detections:
                continue
            used_people.add(pi)
            used_detections.add(di)
            self.people[pi].detection = detections[di]
            self.people[pi].seen = now

        for di, detection in enumerate(detections):
            if di not in used_detections:
                self.people.append(Person(self._next_id, detection, now))
                self._next_id += 1

    def owner_of(self, hand_wrist, now):
        """Return the person on screen this hand belongs to, or None."""
        present = [p for p in self.people if p.seen == now]
        best, best_distance = None, math.inf
        for person in present:
            distance = min(math.dist(w, hand_wrist) for w in person.detection.wrists)
            limit = max(OWNER_MAX * self.frame_width,
                        0.6 * person.detection.shoulder_width)
            if distance <= limit and distance < best_distance:
                best, best_distance = person, distance
        # With only one person in view there is nobody to confuse them with.
        if best is None and len(present) == 1:
            return present[0]
        return best

    def restore_all(self):
        for person in self.people:
            person.vanished = False
