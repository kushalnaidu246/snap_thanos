"""Snap your fingers and disappear.

Keys:  B capture background   R bring everyone back   SPACE test snap
       D debug overlay        S save snapshot       Q / Esc quit
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

import effects
from gesture import SnapDetector, index_reach, measure
from tracking import Detection, PeopleTracker

MODELS = Path(__file__).parent / "models"
WINDOW = "Snap Vanish"
COUNTDOWN = 5.0          # seconds to step out of the frame
BACKGROUND_FRAMES = 30
FLASH_SECONDS = 0.35


def create_landmarkers(max_people):
    vision = mp.tasks.vision

    def base(name):
        path = MODELS / name
        if not path.exists():
            sys.exit(f"Missing model {path}. Run: ./setup.sh")
        return mp.tasks.BaseOptions(model_asset_path=str(path))

    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=base("hand_landmarker.task"),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=max_people * 2,
        min_hand_detection_confidence=0.4,
        min_tracking_confidence=0.4,
    ))
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=base("pose_landmarker_full.task"),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=max_people,
        output_segmentation_masks=True,
    ))
    return hands, pose


def to_pixels(landmarks, width, height):
    return [(p.x * width, p.y * height) for p in landmarks]


def read_detections(result, width, height):
    detections = []
    for landmarks, mask_image in zip(result.pose_landmarks, result.segmentation_masks or []):
        points = to_pixels(landmarks, width, height)
        nose, left, right = points[0], points[11], points[12]
        center = tuple(sum(axis) / 3 for axis in zip(nose, left, right))
        mask = np.squeeze(mask_image.numpy_view()).astype(np.float32).copy()
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height))
        detections.append(Detection(
            center=center,
            wrists=[points[15], points[16]],
            shoulder_width=float(np.hypot(left[0] - right[0], left[1] - right[1])),
            mask=mask,
            points=points,
            visibility=[p.visibility for p in landmarks],
        ))
    return detections


def hands_of(person, hands):
    """The detected hands that sit at the end of this person's arms."""
    reach = max(60.0, 0.7 * person.detection.shoulder_width)
    return [h for h in hands
            if any(np.hypot(h[0][0] - x, h[0][1] - y) <= reach
                   for x, y in person.detection.wrists)]


def render(frame, background, tracker, eraser, dust, dt, now, hands=()):
    """Advance every dissolve and composite the output frame."""
    active = any(p.vanished or p.progress > 0 for p in tracker.people)
    if not active:
        tracker.clean = 0.0
        output = frame.copy()
        dust.step(dt)
        dust.draw(output)
        return output

    everyone = np.zeros(frame.shape[:2], np.float32)
    keep = np.zeros(frame.shape[:2], np.float32)
    for person in tracker.people:
        everyone = np.maximum(everyone, person.detection.mask)
        if not person.vanished and person.progress <= 0 and person.seen == now:
            keep = np.maximum(keep, person.detection.mask)
    wide = cv2.dilate((everyone > 0.2).astype(np.uint8), eraser.edge).astype(np.float32)
    plate = effects.match_lighting(background, frame, wide)

    erase = np.zeros(frame.shape[:2], np.float32)
    tinted = frame.copy()
    for person in tracker.people:
        before = person.progress
        if person.vanished:
            if person.anchor is None:
                person.anchor = eraser.anchor(person.detection)
            person.progress = min(1.0, before + dt / effects.DISSOLVE_SECONDS)
        else:
            person.progress = max(0.0, before - dt / effects.RESTORE_SECONDS)
        if person.progress <= 0:
            person.anchor = person.silhouette = None
            continue

        # A briefly lost person keeps their last outline, which stops flicker.
        if person.seen == now or person.silhouette is None:
            person.silhouette = eraser.silhouette(
                frame, plate, person.detection, hands_of(person, hands))
        order = eraser.order(person.anchor, person.detection.center)
        erase = np.maximum(
            erase, effects.gone_alpha(person.silhouette, order, person.progress))
        if person.vanished:
            effects.ash_tint(tinted, plate, person.silhouette, order, person.progress)
            if person.seen == now and person.progress > before:
                dust.spawn_from(person.silhouette, person.detection.mask, order,
                                before, person.progress, frame)

    # People who are still here are never painted over or turned to ash.
    protect = np.clip((keep - 0.4) * 3.0, 0.0, 1.0)
    if protect.any():
        solid = protect > 0.5
        tinted[solid] = frame[solid]
    output = effects.blend(tinted, plate, erase * (1.0 - protect))

    # Once everyone in view is gone, fade to the clean background, which
    # removes any leftover edges, shadows or held objects.
    if tracker.people and all(p.vanished and p.progress >= 1.0 for p in tracker.people):
        tracker.clean = min(1.0, tracker.clean + dt / 0.8)
        output = cv2.addWeighted(output, 1.0 - tracker.clean, plate, tracker.clean, 0)
    else:
        tracker.clean = 0.0

    dust.step(dt)
    dust.draw(output)
    return output


def draw_debug(image, hands, shapes, tracker, now):
    for points, shape in zip(hands, shapes):
        for x, y in points:
            cv2.circle(image, (int(x), int(y)), 3, (0, 255, 255), -1)
        values = measure(shape)
        if values:
            gap, reach, _ = values
            x, y = points[0]
            cv2.putText(image, f"gap {gap:.2f} reach {reach:.2f} index {index_reach(shape):.2f}", (int(x) - 70, int(y) + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2, cv2.LINE_AA)
    for person in tracker.people:
        if person.seen == now:
            x, y = person.detection.center
            cv2.putText(image, f"#{person.id}", (int(x), int(y)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2, cv2.LINE_AA)


def save_snapshot(frame, background, output, tracker):
    """Save what the app sees, for tracking down visual problems. Stays local."""
    folder = Path("captures") / time.strftime("%H%M%S")
    folder.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(folder / "camera.png"), frame)
    cv2.imwrite(str(folder / "background.png"), background)
    cv2.imwrite(str(folder / "result.png"), output)
    for person in tracker.people:
        mask = (person.detection.mask * 255).astype(np.uint8)
        cv2.imwrite(str(folder / f"person{person.id}_body.png"), mask)
        if person.silhouette is not None:
            cv2.imwrite(str(folder / f"person{person.id}_outline.png"),
                        person.silhouette * 255)
    return folder


def open_camera(index):
    camera = cv2.VideoCapture(index)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(60):  # the first frames after opening are often empty
        ok, frame = camera.read()
        if ok:
            return camera, frame
        time.sleep(0.05)
    sys.exit(
        "Could not read from the camera.\n"
        "Allow your terminal in System Settings > Privacy & Security > Camera, "
        "restart the terminal, and try again. You can also try --camera 1."
    )


def main():
    parser = argparse.ArgumentParser(description="Snap your fingers and disappear.")
    parser.add_argument("--camera", type=int, default=0, help="camera index")
    parser.add_argument("--people", type=int, default=3, help="most people to track")
    args = parser.parse_args()

    hand_model, pose_model = create_landmarkers(args.people)
    camera, first = open_camera(args.camera)
    height, width = first.shape[:2]

    detector = SnapDetector()
    tracker = PeopleTracker(width)
    eraser = effects.Eraser(width, height)
    dust = effects.Dust()

    background = None
    capture_at = None
    samples = []
    debug = False
    flash_until = 0.0
    last = start = time.monotonic()
    last_stamp = -1

    print("Click the video window, press B, then leave the frame.")
    print("R restore | SPACE test | D debug | S save snapshot | Q quit")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                print("Camera stopped sending frames.")
                break
            frame = cv2.flip(frame, 1)  # mirror view
            now = time.monotonic()
            dt = min(now - last, 0.1)
            last = now

            stamp = max(int((now - start) * 1000), last_stamp + 1)
            last_stamp = stamp
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hand_result = hand_model.detect_for_video(image, stamp)
            pose_result = pose_model.detect_for_video(image, stamp)

            hands = [to_pixels(h, width, height) for h in hand_result.hand_landmarks]
            # 3D hand shapes work whichever side of the hand faces the camera.
            shapes = [[(p.x, p.y, p.z) for p in h]
                      for h in hand_result.hand_world_landmarks]
            tracker.update(read_detections(pose_result, width, height), now)
            snaps = detector.update(hands, now, shapes)

            if capture_at is not None or background is None:
                output = frame.copy()
            else:
                for wrist in snaps:
                    person = tracker.owner_of(wrist, now)
                    if person is None:
                        print("Snap seen, but no matching body")
                    elif not person.vanished:
                        person.vanished = True
                        flash_until = now + FLASH_SECONDS
                        print(f"SNAP! Person #{person.id}")
                output = render(frame, background, tracker, eraser, dust, dt, now, hands)
                if now < flash_until:
                    strength = 0.55 * (flash_until - now) / FLASH_SECONDS
                    output = cv2.addWeighted(output, 1 - strength,
                                             np.full_like(output, 255), strength, 0)
            clean_output = output.copy()

            if debug:
                draw_debug(output, hands, shapes, tracker, now)

            if capture_at is not None and now >= capture_at:
                if not samples:
                    print("Capturing background...")
                samples.append(frame)
                if len(samples) >= BACKGROUND_FRAMES:
                    # The median drops sensor noise and brief movement.
                    background = np.median(np.stack(samples), axis=0).astype(np.uint8)
                    capture_at, samples = None, []
                    print("Background saved. Come back and snap!")

            cv2.imshow(WINDOW, output)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("b"):
                capture_at, samples = now + COUNTDOWN, []
                print(f"Step out of the frame. Capturing in {COUNTDOWN:.0f} seconds...")
                tracker.restore_all()
                for person in tracker.people:
                    person.progress = 0.0
                    person.anchor = person.silhouette = None
                tracker.clean = 0.0
                dust.clear()
            elif key == ord("r"):
                tracker.restore_all()
            elif key == ord("s") and background is not None:
                folder = save_snapshot(frame, background, clean_output, tracker)
                print(f"Saved to {folder}")
            elif key == ord("d"):
                debug = not debug
            elif key == ord(" ") and background is not None and capture_at is None:
                present = [p for p in tracker.people if p.seen == now and not p.vanished]
                if present:
                    max(present, key=lambda p: p.detection.shoulder_width).vanished = True
                    flash_until = now + FLASH_SECONDS
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()
        hand_model.close()
        pose_model.close()


if __name__ == "__main__":
    main()
