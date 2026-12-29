"""Remember the boxes on the table, and tell which sides of a box the robot can reach."""

import math

import numpy as np

from . import geometry as g
from .boxes import Box, contains, outline, STANDING, TILTED, upright_pose
from .detector import tag_corners

DRIFT = 0.002 ** 2  # variance added between two sightings, so a nudged box is followed


class _Track:
    def __init__(self, number, box):
        self.number, self.box = number, box
        self.hits, self.misses = 1, 0

    def update(self, seen, jump):
        old = self.box
        self.hits += 1
        self.misses = 0
        moved = np.linalg.norm(seen.centre - old.centre) > jump
        if seen.kind == TILTED or seen.kind != old.kind or moved:
            self.box = seen
            return
        prior = old.covariance + np.eye(4) * DRIFT
        gain = prior @ np.linalg.inv(prior + seen.covariance)
        # Successive errors are alike (the same mount, the same pose), so never trust the past too much.
        gain = np.maximum(np.diag(gain), 0.15)
        change = np.append(seen.centre - old.centre, g.wrap(seen.yaw - old.yaw, seen.yaw_period))
        state = np.append(old.centre, old.yaw) + gain * change
        covariance = (1 - gain)[:, None] * prior * (1 - gain) + gain[:, None] * seen.covariance * gain
        self.box = Box(seen.kind, upright_pose(seen.kind, state[:3], state[3]), covariance,
                       old.confidence + 0.3 * (seen.confidence - old.confidence), seen.rms, seen.tags,
                       seen.tag_id, seen.unique, seen.id)


class Tracker:
    """Boxes in the map frame."""

    def __init__(self, settings, size, tag_size, mount, min_side_px, max_range):
        self.settings, self.size, self.mount = settings, size, mount
        self.min_side, self.max_range = min_side_px, max_range
        self.tracks = []
        self._next = 1
        half = size[2] / 2
        faces = [g.transform(g.rot_x(k * math.pi / 2), g.rot_x(k * math.pi / 2)[:, 2] * half) for k in range(4)]
        self._faces = [(face[:3, 3], face[:3, 2], g.apply(face, tag_corners(tag_size))) for face in faces]

    def boxes(self):
        result = []
        for track in self.tracks:
            if track.hits >= self.settings['confirm_hits']:
                if not track.box.unique:
                    track.box.id = f'box_{track.number}'
                result.append(track.box)
        return result

    def update(self, seen, map_from_base, camera):
        """Take in the boxes of one image, given in the map frame."""
        limit = self.settings['match_distance']
        # A box with its own id is the same box wherever it went. The others must be where they were.
        pairs = sorted(
            ((0.0 if b.unique else float(np.linalg.norm(t.box.centre - b.centre)), i, j)
             for i, t in enumerate(self.tracks) for j, b in enumerate(seen)
             if t.box.tag_id == b.tag_id and (b.unique or t.box.kind == b.kind)),
            key=lambda p: p[0])
        used_tracks, used_boxes = set(), set()
        for distance, i, j in pairs:
            if distance > limit:
                break
            if i not in used_tracks and j not in used_boxes:
                self.tracks[i].update(seen[j], limit)
                used_tracks.add(i)
                used_boxes.add(j)
        new = [box for j, box in enumerate(seen) if j not in used_boxes]
        camera_from_map = self.mount.camera_from_base @ g.inverse(map_from_base)
        everything = [t.box for t in self.tracks] + new
        kept = []
        for i, track in enumerate(self.tracks):
            if i not in used_tracks:
                # Another box now fills this place, or the box should be in view and is not.
                if any(contains(b, track.box.centre, self.size) for b in seen) or \
                        self._should_be_seen(track.box, camera_from_map, camera, everything):
                    track.misses += 1
                    if track.hits < self.settings['confirm_hits']:
                        continue
            if track.misses < self.settings['max_misses']:
                kept.append(track)
        self.tracks = kept
        for box in new:
            self.tracks.append(_Track(self._next, box))
            self._next += 1

    def remove(self, inside):
        """Forget the boxes for which inside(box) is true."""
        self.tracks = [t for t in self.tracks if not inside(t.box)]

    def _should_be_seen(self, box, camera_from_map, camera, others):
        """Whether at least one tag of the box is clearly in view."""
        eye = g.inverse(camera_from_map)[:3, 3]
        if np.linalg.norm((box.centre - eye)[:2]) > self.max_range:
            return False
        for centre, normal, corners in self._faces:
            centre, normal = g.apply(box.pose, centre), box.pose[:3, :3] @ normal
            sight = eye - centre
            if normal @ sight < 0.2 * np.linalg.norm(sight):
                continue
            points = g.apply(camera_from_map @ box.pose, corners)
            # Off to the side, the distortion model is not valid and may fold points back into the image.
            if (points[:, 2] < 0.05).any() or np.abs(points[:, :2] / points[:, 2:]).max() > 2:
                continue
            pixels = camera.project(points)
            margin = 0.03 * camera.width
            inside = (pixels > margin).all() and (pixels < [camera.width - margin, camera.height - margin]).all()
            side = np.linalg.norm(pixels - np.roll(pixels, -1, axis=0), axis=1).min()
            if inside and side > 1.4 * self.min_side and not any(
                    self._blocks(other, eye, g.apply(box.pose, corners)) for other in others if other is not box):
                return True
        return False

    def _blocks(self, box, start, ends):
        """Whether the box is in the way of any of the segments from start to ends."""
        matrix = g.inverse(box.pose)
        a, b = g.apply(matrix, start), g.apply(matrix, ends)
        step = np.where(np.abs(b - a) < 1e-9, 1e-9, b - a)
        half = np.array(self.size) / 2 - 0.005
        one, two = (-half - a) / step, (half - a) / step
        near, far = np.minimum(one, two).max(axis=1), np.maximum(one, two).min(axis=1)
        return bool(((near < np.minimum(far, 0.98)) & (far > 0)).any())


def _overlap(a, b):
    """Whether two convex outlines overlap (separating axis test)."""
    for polygon in (a, b):
        edges = np.roll(polygon, -1, axis=0) - polygon
        for normal in np.column_stack([-edges[:, 1], edges[:, 0]]):
            p, q = a @ normal, b @ normal
            if p.max() <= q.min() or q.max() <= p.min():
                return False
    return True


def find_access(boxes, size, robot, table=None):
    """Fill in box.access: 'top' is true with nothing on the box, and '+x', '-x', '+y', '-y' are true
    where the robot has room to stand in front of that side.

    The sides are in the frame of box.yaw. table is the size of the table when the boxes are in the
    map frame.
    """
    outlines = [outline(b, size) for b in boxes]
    room = robot['front'] + robot['rear'] + robot['approach_margin']
    half_width = robot['width'] / 2 + robot['approach_margin']
    for i, box in enumerate(boxes):
        box.access = {'top': not any(
            j != i and b.centre[2] > box.centre[2] + 0.05 and _overlap(outlines[i] * 0.98 + 0.02 * box.centre[:2],
                                                                       outlines[j])
            for j, b in enumerate(boxes))}
        if box.kind == TILTED:
            continue
        along = size[1] / 2 if box.kind == STANDING else size[0] / 2
        yaw = box.yaw
        for name, turn, reach in (('+x', 0, along), ('+y', math.pi / 2, size[1] / 2),
                                  ('-x', math.pi, along), ('-y', -math.pi / 2, size[1] / 2)):
            c, s = math.cos(yaw + turn), math.sin(yaw + turn)
            near, far = reach + 0.005, reach + room
            area = np.array([[near, half_width], [far, half_width], [far, -half_width], [near, -half_width]])
            area = area @ np.array([[c, s], [-s, c]]) + box.centre[:2]
            free = table is None or ((area >= 0) & (area <= table)).all()
            box.access[name] = bool(free) and not any(
                j != i and _overlap(area, other) for j, other in enumerate(outlines))
