"""Erasing a person against the saved background, with a Thanos-style dust effect."""

import cv2
import numpy as np

DISSOLVE_SECONDS = 4.5
RESTORE_SECONDS = 1.2
START_DELAY = 0.12        # of the dissolve: the pause between snap and first ash
ASH_LEAD = 0.16           # how far ahead of the crumbling edge skin turns to ash
ASH_COLOR = np.array([38, 58, 82], np.float32)  # BGR, dark warm brown

EDGE_GROW = 0.025         # of frame width: padding around the body, hides outlines
SEARCH_GROW = 0.36        # of frame width: how far to look for missed body parts
DIFF_THRESHOLD = 26       # 0..255 change from the background that counts as "you"

MAX_PARTICLES = 22000
SPAWN_PER_FRAME = 1100
PIXELS_PER_PARTICLE = 7

ARM_SEGMENTS = ((11, 13), (13, 15), (15, 19), (12, 14), (14, 16), (16, 20))


def _ellipse(size):
    size = max(3, int(size) | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


class Eraser:
    def __init__(self, width, height):
        self.width, self.height = width, height
        self.rng = np.random.default_rng()

        # Clumpy noise makes the body break into ragged pieces.
        clumps = self._noise(28) * 0.65 + self._noise(7) * 0.35
        clumps -= clumps.min()
        self.noise = clumps / clumps.max()

        self.edge = _ellipse(width * EDGE_GROW)
        # The silhouette search runs at quarter size to stay fast.
        self.small = (width // 4, height // 4)
        self.search = _ellipse(width * SEARCH_GROW / 4)

    def _noise(self, cell):
        shape = (self.height // cell + 2, self.width // cell + 2)
        coarse = self.rng.random(shape).astype(np.float32)
        return cv2.resize(coarse, (self.width, self.height), interpolation=cv2.INTER_CUBIC)

    def silhouette(self, frame, plate, detection, hands):
        """A generous 0/1 outline of one person.

        The body model often misses raised hands, hair and loose clothing, so
        this adds the arm skeleton, the detected hands, and any nearby pixels
        that differ from the empty background. Erasing too much is harmless,
        because what gets painted in is the real background.
        """
        body = (detection.mask > 0.2).astype(np.uint8)

        thickness = max(8, int(detection.shoulder_width * 0.28))
        if detection.points:
            for a, b in ARM_SEGMENTS:
                if min(detection.visibility[a], detection.visibility[b]) > 0.5:
                    start = tuple(int(v) for v in detection.points[a])
                    end = tuple(int(v) for v in detection.points[b])
                    cv2.line(body, start, end, 1, thickness)
        for hand in hands:
            hull = cv2.convexHull(np.array(hand, np.int32))
            cv2.fillConvexPoly(body, hull, 1)
            cv2.polylines(body, [hull], True, 1, max(8, thickness // 2))

        small_frame = cv2.resize(frame, self.small, interpolation=cv2.INTER_AREA)
        small_plate = cv2.resize(plate, self.small, interpolation=cv2.INTER_AREA)
        change = cv2.absdiff(small_frame, small_plate).max(axis=2)
        changed = (change > DIFF_THRESHOLD).astype(np.uint8)
        changed = cv2.morphologyEx(changed, cv2.MORPH_OPEN, _ellipse(3))
        changed = cv2.morphologyEx(changed, cv2.MORPH_CLOSE, _ellipse(7))

        small_body = cv2.resize(body, self.small, interpolation=cv2.INTER_NEAREST)
        near = cv2.dilate(small_body, self.search)
        # Keep only the changed regions that are attached to the body.
        _, labels = cv2.connectedComponents(((changed & near) | small_body).astype(np.uint8))
        attached = np.unique(labels[small_body > 0])
        extra = np.isin(labels, attached[attached > 0]).astype(np.uint8)
        extra = cv2.resize(extra, (self.width, self.height), interpolation=cv2.INTER_NEAREST)

        return cv2.dilate(body | extra, self.edge)

    def anchor(self, detection):
        """The person's box relative to their body centre, taken at the snap."""
        ys, xs = np.nonzero(detection.mask > 0.4)
        cx, cy = detection.center
        if not len(xs):
            return (-self.width / 4, -self.height / 4, self.width / 4, self.height / 2)
        return (xs.min() - cx, ys.min() - cy, xs.max() - cx, ys.max() - cy)

    def order(self, anchor, center):
        """When (0..1) each pixel crumbles: top and right of the body go first."""
        x0, y0, x1, y1 = anchor
        cx, cy = center
        x = np.arange(self.width, dtype=np.float32)
        y = np.arange(self.height, dtype=np.float32)
        from_right = np.clip((cx + x1 - x) / max(x1 - x0, 1), 0, 1)
        from_top = np.clip((y - cy - y0) / max(y1 - y0, 1), 0, 1)
        sweep = 0.6 * from_right[None, :] + 0.4 * from_top[:, None]
        mixed = 0.68 * sweep + 0.32 * self.noise
        return (START_DELAY + mixed * (0.96 - START_DELAY)).astype(np.float32)


def gone_alpha(silhouette, order, progress):
    """Alpha of the part of this person that has already disappeared."""
    gone = np.clip((progress - order) * 40.0 + 0.5, 0.0, 1.0)
    if progress >= 1.0:
        gone[:] = 1.0
    soft = cv2.GaussianBlur(silhouette.astype(np.float32), (9, 9), 0)
    return soft * gone


def ash_tint(image, plate, silhouette, order, progress):
    """Turn the pixels just ahead of the crumbling edge into ash."""
    lead = np.clip(1.0 - (order - progress) / ASH_LEAD, 0.0, 1.0)
    # Only tint the person: tinting the padding would draw a brown ring.
    person = cv2.absdiff(image, plate).max(axis=2) > DIFF_THRESHOLD
    where = (silhouette > 0) & person & (lead > 0) & (order > progress)
    strength = (lead[where] * 0.85)[:, None]
    pixels = image[where].astype(np.float32)
    grey = pixels.mean(axis=1, keepdims=True) / 128.0
    image[where] = (pixels * (1 - strength) + ASH_COLOR * grey * strength).astype(np.uint8)


def match_lighting(background, frame, people_area):
    """Nudge the saved background toward the camera's current exposure."""
    clear = people_area[::8, ::8] < 0.01
    if clear.sum() < 200:
        return background
    now = np.median(frame[::8, ::8][clear], axis=0)
    then = np.median(background[::8, ::8][clear], axis=0)
    gain = np.clip(now / np.maximum(then, 1.0), 0.8, 1.25)
    return cv2.multiply(background, (*gain.tolist(), 1.0))


def blend(frame, background, alpha):
    """Show background where alpha is 1 and the camera where alpha is 0."""
    a = alpha[..., None]
    return (frame * (1.0 - a) + background * a).astype(np.uint8)


class Dust:
    """Ash flakes that break loose, hang for a moment, then blow away."""

    FIELDS = ("pos", "vel", "color", "age", "life", "size")

    def __init__(self):
        self.rng = np.random.default_rng()
        self.clear()

    def clear(self):
        self.pos = np.empty((0, 2), np.float32)
        self.vel = np.empty((0, 2), np.float32)
        self.color = np.empty((0, 3), np.float32)
        self.age = np.empty(0, np.float32)
        self.life = np.empty(0, np.float32)
        self.size = np.empty(0, np.int8)

    def spawn_from(self, silhouette, body, order, before, after, frame):
        """Release flakes from the pixels that crumbled during this frame."""
        # Flakes come from the body itself, not from the padding around it.
        band = (order >= before) & (order < after) & (silhouette > 0) & (body > 0.3)
        ys, xs = np.nonzero(band)
        count = min(len(xs) // PIXELS_PER_PARTICLE, SPAWN_PER_FRAME)
        if count:
            pick = self.rng.choice(len(xs), count, replace=False)
            self.spawn(xs[pick], ys[pick], frame)

    def spawn(self, xs, ys, frame):
        n = len(xs)
        brightness = self.rng.uniform(0.55, 1.15, (n, 1))
        original = frame[ys, xs].astype(np.float32)
        color = np.clip((original * 0.35 + ASH_COLOR * 0.65) * brightness, 0, 255)
        new = {
            "pos": np.stack([xs, ys], axis=1),
            "vel": np.stack([self.rng.normal(12, 18, n), self.rng.normal(-8, 18, n)], axis=1),
            "color": color,
            "age": np.zeros(n),
            "life": self.rng.uniform(1.1, 2.6, n),
            "size": self.rng.choice([2, 3, 4, 5], n, p=[0.28, 0.34, 0.24, 0.14]),
        }
        for name in self.FIELDS:
            old = getattr(self, name)
            joined = np.concatenate([old, new[name].astype(old.dtype)])
            setattr(self, name, joined[-MAX_PARTICLES:])

    def step(self, dt):
        n = len(self.age)
        if not n:
            return
        self.age += dt
        # The wind takes hold gradually, with swirls that depend on position.
        pull = np.clip(self.age / 0.7, 0, 1)
        swirl_x = np.sin(self.pos[:, 1] * 0.022 + self.age * 3.1)
        swirl_y = np.cos(self.pos[:, 0] * 0.018 + self.age * 2.3)
        self.vel[:, 0] += (pull * 230 + swirl_x * 90) * dt
        self.vel[:, 1] += (pull * -70 + swirl_y * 110) * dt
        self.vel += (self.rng.standard_normal((n, 2)) * 120 * dt).astype(np.float32)
        self.vel *= 1.0 - 0.35 * dt
        self.pos += self.vel * dt
        alive = self.age < self.life
        for name in self.FIELDS:
            setattr(self, name, getattr(self, name)[alive])

    def draw(self, image):
        if not len(self.age):
            return
        height, width = image.shape[:2]
        left = self.age / self.life
        # Flakes shrink and fade as they age.
        size = np.maximum(1, np.round(self.size * (1.0 - 0.55 * left))).astype(np.int8)
        alpha = np.clip((1.0 - left) * 2.2, 0, 1)
        xy = self.pos.astype(np.int32)
        inside = ((xy[:, 0] >= 0) & (xy[:, 0] < width - 5)
                  & (xy[:, 1] >= 0) & (xy[:, 1] < height - 5))
        for dy in range(5):
            for dx in range(5):
                use = inside & (size > max(dx, dy))
                # Trimmed corners make larger flakes look less square.
                corner = ((dx == 0) | (dx == size - 1)) & ((dy == 0) | (dy == size - 1))
                use &= (size < 3) | ~corner
                if not use.any():
                    continue
                x, y, a = xy[use, 0] + dx, xy[use, 1] + dy, alpha[use][:, None]
                image[y, x] = (image[y, x] * (1 - a) + self.color[use] * a).astype(np.uint8)
