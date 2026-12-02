"""Tests for snap detection and person matching (no camera or libraries needed)."""

import unittest

from gesture import SnapDetector
from tracking import Detection, PeopleTracker


def hand(thumb, middle, wrist=(500, 500)):
    """Hand with a 100px palm; thumb and middle tips are offsets from the wrist."""
    points = [wrist] * 21
    points[9] = (wrist[0], wrist[1] - 100)
    points[4] = (wrist[0] + thumb[0], wrist[1] + thumb[1])
    points[12] = (wrist[0] + middle[0], wrist[1] + middle[1])
    return points


READY = hand(thumb=(-20, -140), middle=(-10, -145))
DONE = hand(thumb=(-70, -130), middle=(0, -80))
OPEN = hand(thumb=(-100, -90), middle=(0, -190))


def body(x, wrist):
    return Detection(center=(x, 300), wrists=[wrist, (x, 600)], shoulder_width=150)


def back_hand(middle, index):
    """Back-of-hand view: only how far up the middle and index fingers are."""
    points = hand(thumb=(-60, -90), middle=(0, -middle))
    points[8] = (points[0][0] - 40, points[0][1] - index)
    return points


UP = back_hand(middle=175, index=185)
DROPPED = back_hand(middle=90, index=185)
FIST = back_hand(middle=90, index=90)


class SnapTests(unittest.TestCase):
    def run_frames(self, frames, step=0.05):
        detector, count = SnapDetector(), 0
        for i, pose in enumerate(frames):
            count += len(detector.update([pose] if pose else [], i * step))
        return count

    def test_movie_snap_with_back_of_hand(self):
        self.assertEqual(self.run_frames([UP, UP, DROPPED, DROPPED]), 1)

    def test_making_a_fist_is_not_a_snap(self):
        self.assertEqual(self.run_frames([UP, UP, FIST, FIST]), 0)

    def test_slowly_folding_the_finger_is_not_a_snap(self):
        self.assertEqual(self.run_frames([UP, DROPPED], step=0.7), 0)

    def test_snap_fires_once(self):
        self.assertEqual(self.run_frames([READY, READY, DONE, DONE]), 1)

    def test_survives_a_blurred_frame(self):
        self.assertEqual(self.run_frames([READY, None, DONE]), 1)

    def test_opening_a_pinch_is_not_a_snap(self):
        self.assertEqual(self.run_frames([READY, OPEN, OPEN]), 0)

    def test_fist_without_touch_is_not_a_snap(self):
        self.assertEqual(self.run_frames([OPEN, DONE]), 0)

    def test_slow_motion_is_not_a_snap(self):
        self.assertEqual(self.run_frames([READY, DONE], step=0.7), 0)


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = PeopleTracker(1280)
        self.tracker.update([body(300, (200, 400)), body(900, (1000, 400))], 0.0)

    def test_snap_goes_to_the_nearest_wrist(self):
        self.assertEqual(self.tracker.owner_of((1010, 390), 0.0).id, 2)
        self.assertEqual(self.tracker.owner_of((210, 390), 0.0).id, 1)

    def test_unrelated_hand_has_no_owner(self):
        self.assertIsNone(self.tracker.owner_of((600, 50), 0.0))

    def test_identity_ignores_detection_order(self):
        self.tracker.people[1].vanished = True
        self.tracker.update([body(920, (1000, 400)), body(310, (200, 400))], 0.1)
        self.assertEqual([p.vanished for p in self.tracker.people], [False, True])
        self.assertEqual(self.tracker.people[1].detection.center[0], 920)

    def test_duplicate_body_is_ignored(self):
        self.tracker.update([body(300, (200, 400)), body(320, (210, 400)),
                             body(900, (1000, 400))], 0.1)
        self.assertEqual(len(self.tracker.people), 2)

    def test_lone_person_keeps_identity_after_a_big_jump(self):
        tracker = PeopleTracker(1280)
        tracker.update([body(200, (100, 400))], 0.0)
        tracker.people[0].vanished = True
        tracker.update([body(1000, (900, 400))], 0.1)
        self.assertEqual([p.vanished for p in tracker.people], [True])

    def test_vanished_person_is_remembered_longer(self):
        self.tracker.people[1].vanished = True
        self.tracker.update([], 5.0)
        self.assertEqual([p.id for p in self.tracker.people], [2])


if __name__ == "__main__":
    unittest.main()
