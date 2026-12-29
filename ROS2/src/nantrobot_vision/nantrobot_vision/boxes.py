"""Box poses from the tags on their long faces.

Every long face of a box carries the same id, which may be shared with other boxes. A single flat tag
seen from afar has two plausible orientations. Boxes rest on the table or on each other, so each tag is
tried in every upright orientation close to what the camera measured, with x, y, z and yaw free. The
heights at which a box can rest and the other tags of the same box decide between the candidates.
"""

from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from . import geometry as g
from .detector import tag_corners

LYING, STANDING, TILTED = 'lying', 'standing', 'tilted'
HEIGHT_SIGMA = 0.004  # how exactly stacked boxes keep their nominal height


@dataclass
class Box:
    kind: str
    pose: np.ndarray        # 4x4, box frame: origin at the centre, x along the length
    covariance: np.ndarray  # over (x, y, z, yaw)
    confidence: float       # 0..1, low when another orientation fits almost as well
    rms: float
    tags: int = 1
    tag_id: int = -1
    unique: bool = False    # no other box carries tag_id
    id: str = ''
    access: dict = field(default_factory=dict)

    @property
    def centre(self):
        return self.pose[:3, 3]

    @property
    def yaw(self):
        """Direction of the length of a lying box, or of a side of a standing one."""
        return g.yaw_of(self.pose) if self.kind != STANDING else math.atan2(self.pose[1, 1], self.pose[0, 1])

    @property
    def yaw_period(self):
        return math.pi / 2 if self.kind == STANDING else math.pi

    def moved(self, matrix):
        """Return the box in another frame, for a matrix that is a planar motion."""
        turn = np.eye(4)
        turn[:3, :3] = matrix[:3, :3]
        return Box(self.kind, matrix @ self.pose, turn @ self.covariance @ turn.T, self.confidence, self.rms,
                   self.tags, self.tag_id, self.unique, self.id, dict(self.access))


def upright_pose(kind, centre, yaw):
    """Build the pose of a lying or standing box, with the yaw wrapped to the box's symmetry."""
    if kind == STANDING:
        # x (length) up, y along the yaw direction.
        yaw = g.wrap(yaw, math.pi / 2)
        rotation = np.column_stack([[0, 0, 1], [math.cos(yaw), math.sin(yaw), 0], [-math.sin(yaw), math.cos(yaw), 0]])
    else:
        rotation = g.rot_z(g.wrap(yaw, math.pi))
    return g.transform(rotation, centre)


def outline(box, size):
    """Corners of the box seen from above, in order. (4, 2)."""
    half = np.array(size) / 2
    if box.kind == TILTED:
        points = g.apply(box.pose, [[x, y, z] for x in (-half[0], half[0]) for y in (-half[1], half[1])
                                    for z in (-half[2], half[2])])[:, :2]
        return cv2.convexHull(points.astype(np.float32)).reshape(-1, 2).astype(float)
    length = half[1] if box.kind == STANDING else half[0]
    c, s = math.cos(box.yaw), math.sin(box.yaw)
    local = np.array([[length, half[1]], [-length, half[1]], [-length, -half[1]], [length, -half[1]]])
    return local @ np.array([[c, s], [-s, c]]) + box.centre[:2]


class _Candidate:
    __slots__ = ('kind', 'model', 'state', 'cost', 'rms', 'information', 'support')

    def __init__(self, kind, model, state, cost, rms, information):
        self.kind, self.model, self.state = kind, model, state
        self.cost, self.rms, self.information = cost, rms, information
        self.support = 0


class BoxEstimator:
    def __init__(self, settings, fixed_tags, mount, corner_sigma_px):
        self.settings = settings
        self.size = settings['size']
        self.shared = set(settings['shared_tag_ids'])
        unique = settings['unique_tag_ids']
        self.unique = None if unique == 'all' else set(unique)
        self.excluded = set(fixed_tags) | set(settings['ignored_tag_ids'])
        self.mount = mount
        self.sigma = corner_sigma_px
        self.corners = tag_corners(settings['tag_size'])
        self.heights = {LYING: np.array(settings['lying_heights'], dtype=float),
                        STANDING: np.array(settings['standing_heights'], dtype=float)}
        self.models = self._models()

    def _models(self):
        """List the ways a tag can sit on an upright box: which of the tag's axes points up.

        Each entry holds the up axis in the tag frame, the kind of box, the tag corners relative to
        the box centre at yaw 0, and the turn from tag to box at yaw 0.
        """
        length_axis = 0 if self.settings['tag_x_along_length'] else 1
        half = self.size[2] / 2
        models = []
        for axis, sign in ((2, 1), (0, 1), (0, -1), (1, 1), (1, -1)):
            up = np.zeros(3)
            up[axis] = sign
            kind = STANDING if axis == length_axis else LYING
            # The box length, or the tag's outward side for a standing box, points along x at yaw 0.
            ahead = np.eye(3)[2 if kind == STANDING else length_axis]
            turn = np.stack([ahead, np.cross(up, ahead), up])
            points = self.corners @ turn.T + half * turn[:, 2]
            models.append((up, kind, points, turn))
        return models

    def estimate(self, tags, focal):
        """Return the boxes seen in one image, in base_link."""
        tags = [t for t in tags if self._is_box(t.id)]
        options = [self._candidates(t, focal) for t in tags]
        self._count_support(tags, options)
        chosen = []
        for tag, (candidates, free) in zip(tags, options):
            # A small tag must fit better than a large one, in pixels, to mean the same.
            limit = min(self.settings['max_rms_px'], 0.5 + 0.05 * tag.side)
            candidates = [c for c in candidates if c.rms <= limit]
            if candidates:
                candidates.sort(key=lambda c: c.cost - 9 * c.support)
                chosen.append((tag, candidates))
            elif free is not None and tag.side > 25:  # a smaller tag is too noisy to tell that a box leans
                chosen.append((tag, free))
        boxes = self._merge(chosen, focal)
        reach = self.settings['max_range']
        return self._without_overlaps([b for b in boxes if np.hypot(*b.centre[:2]) <= reach])

    def _is_box(self, tag_id):
        if tag_id in self.excluded:
            return False
        return tag_id in self.shared or self.unique is None or tag_id in self.unique

    def _candidates(self, tag, focal):
        found = cv2.solvePnPGeneric(self.corners, tag.rays.reshape(4, 1, 2), np.eye(3), None,
                                    flags=cv2.SOLVEPNP_IPPE_SQUARE)
        starts = []
        free = None
        for rvec, tvec in zip(found[1], found[2]):
            rotation = cv2.Rodrigues(rvec)[0]
            if tvec[2, 0] <= 0 or not np.isfinite(rotation).all() or not np.isfinite(tvec).all():
                continue
            pose = self.mount.base_from_camera @ g.transform(rotation, tvec.ravel())
            if free is None:
                free = self._tilted(pose, tag, focal)
            for index, (up, _, _, turn) in enumerate(self.models):
                if pose[2, :3] @ up < math.cos(math.radians(50)):
                    continue
                yaw = g.yaw_of(pose[:3, :3] @ turn.T)
                centre = pose[:3, 3] - g.rot_z(yaw) @ turn[:, 2] * self.size[2] / 2
                starts.append((index, [*centre, yaw]))
        if not starts:
            return [], free
        states = np.array([s for _, s in starts])
        points = np.stack([self.models[i][2] for i, _ in starts])
        rays = np.broadcast_to(tag.rays, (len(starts), 4, 2))
        kinds = [self.models[i][1] for i, _ in starts]
        # Free height first, then again resting at the nearest possible height when there is one.
        states, _, _ = self._fit(states, points, rays, focal)
        nearest = np.array([self._resting_height(k, z) for k, z in zip(kinds, states[:, 2])])
        gap = np.abs(states[:, 2] - nearest)
        resting = np.where(gap < self.settings['height_tolerance'], nearest, np.nan)
        states, rms, information = self._fit(states, points, rays, focal, resting)
        candidates = {}
        for n, (index, _) in enumerate(starts):
            if not (np.isfinite(states[n]).all() and np.isfinite(rms[n])):
                continue
            unlikely = min(gap[n] / 0.01, 5.0) ** 2 / 2
            candidate = _Candidate(kinds[n], points[n], states[n], 4 * (rms[n] / self.sigma) ** 2 + unlikely,
                                   rms[n], information[n])
            if index not in candidates or candidate.cost < candidates[index].cost:
                candidates[index] = candidate
        return list(candidates.values()), free

    def _resting_height(self, kind, z):
        heights = self.heights[kind]
        return heights[np.argmin(np.abs(heights - z))] if len(heights) else np.inf

    def _fit(self, states, points, rays, focal, heights=None):
        """Fit (x, y, z, yaw) to the corners, for all candidates at once.

        points and rays are (candidates, corners, 3 and 2). heights holds a height each box is known
        to rest at, or nan.
        """
        rotation, offset = self.mount.camera_from_base[:3, :3], self.mount.camera_from_base[:3, 3]
        states = states.copy()
        weight = 1 / self.sigma
        for _ in range(7):
            c, s = np.cos(states[:, 3])[:, None], np.sin(states[:, 3])[:, None]
            x, y = points[:, :, 0], points[:, :, 1]
            turned = np.stack([c * x - s * y, s * x + c * y, points[:, :, 2]], axis=2)
            seen = (turned + states[:, None, :3]) @ rotation.T + offset
            depth = np.maximum(seen[:, :, 2:], 0.02)
            image = seen[:, :, :2] / depth
            residual = (image - rays) * focal
            by_yaw = np.stack([-turned[:, :, 1], turned[:, :, 0], np.zeros_like(x)], axis=2) @ rotation.T
            derivative = np.concatenate(
                [np.broadcast_to(rotation, (*x.shape, 3, 3)), by_yaw[:, :, :, None]], axis=3)
            jacobian = (derivative[:, :, :2] - image[:, :, :, None] * derivative[:, :, 2:]) / depth[:, :, :, None]
            jacobian = jacobian.reshape(len(states), -1, 4) * focal * weight
            error = residual.reshape(len(states), -1) * weight
            information = np.einsum('nki,nkj->nij', jacobian, jacobian)
            gradient = np.einsum('nki,nk->ni', jacobian, error)
            if heights is not None:
                known = np.isfinite(heights)
                information[known, 2, 2] += HEIGHT_SIGMA ** -2
                gradient[known, 2] += (states[known, 2] - heights[known]) * HEIGHT_SIGMA ** -2
            damped = information + np.eye(4) * 1e-3
            step = -np.linalg.solve(damped, gradient[:, :, None])[:, :, 0]
            states += np.clip(step, -0.3, 0.3)
            if np.abs(step).max() < 1e-5:
                break
        rms = np.sqrt((residual ** 2).sum(axis=2).mean(axis=1))
        return states, rms, information

    def _count_support(self, tags, options):
        """Favour the candidates that put two tags on one and the same box."""
        for i, (mine, _) in enumerate(options):
            for candidate in mine:
                candidate.support = min(2, sum(
                    any(self._same_box(candidate, other) for other in theirs)
                    for j, (theirs, _) in enumerate(options) if j != i and tags[j].id == tags[i].id))

    @staticmethod
    def _same_box(a, b):
        if a.kind != b.kind or np.linalg.norm(a.state[:3] - b.state[:3]) > 0.035:
            return False
        period = math.pi / 2 if a.kind == STANDING else math.pi
        return abs(g.wrap(a.state[3] - b.state[3], period)) < math.radians(12)

    def _merge(self, chosen, focal):
        boxes, groups = [], []
        for tag, option in chosen:
            if isinstance(option, Box):
                boxes.append(option)
                continue
            best = option[0]
            for group in groups:
                if group[0][0].id == tag.id and self._same_box(group[0][1][0], best):
                    group.append((tag, option))
                    break
            else:
                groups.append([(tag, option)])
        for group in groups:
            tag, options = group[0]
            best = options[0]
            if len(group) > 1:
                best = self._fit_together(group, focal)
                confidence = 1.0
            else:
                gap = options[1].cost - best.cost if len(options) > 1 else 20.0
                confidence = 1 / (1 + math.exp(-gap / 2))
            boxes.append(self._box(best, confidence, len(group), tag.id))
        return boxes

    def _fit_together(self, group, focal):
        first = group[0][1][0]
        period = math.pi / 2 if first.kind == STANDING else math.pi
        points = []
        for _, (candidate, *_) in group:
            turn = candidate.state[3] - first.state[3]
            points.append(candidate.model @ g.rot_z(turn - g.wrap(turn, period)).T)
        height = np.array([self._resting_height(first.kind, first.state[2])])
        height[np.abs(height - first.state[2]) > self.settings['height_tolerance']] = np.nan
        states, rms, information = self._fit(
            first.state[None], np.concatenate(points)[None], np.concatenate([t.rays for t, _ in group])[None],
            focal, height)
        if not np.isfinite(rms[0]) or rms[0] > 2 * self.settings['max_rms_px']:
            return first
        return _Candidate(first.kind, None, states[0], 0.0, rms[0], information[0])

    def _box(self, candidate, confidence, tags, tag_id):
        x, y, z, yaw = candidate.state
        scale = max(1.0, (candidate.rms / self.sigma) ** 2 / 2)
        covariance = np.linalg.inv(candidate.information + np.eye(4) * 1e-6) * scale
        self._add_mount_error(covariance, candidate.state[:3])
        return Box(candidate.kind, upright_pose(candidate.kind, (x, y, z), yaw), covariance, confidence,
                   float(candidate.rms), tags, **self._identity(tag_id))

    def _identity(self, tag_id):
        unique = tag_id not in self.shared
        return {'tag_id': tag_id, 'unique': unique, 'id': f'tag_{tag_id}' if unique else ''}

    def _add_mount_error(self, covariance, position):
        lever = g.skew(position - self.mount.base_from_camera[:3, 3])
        covariance[:3, :3] += lever @ lever.T * self.mount.angle_sigma ** 2
        covariance[:3, :3] += np.eye(3) * self.mount.position_sigma ** 2
        covariance[3, 3] += self.mount.angle_sigma ** 2

    def _tilted(self, tag_pose, tag, focal):
        """Pose of a box that leans, straight from the tag's own 6-DOF pose."""
        turn = np.eye(3) if self.settings['tag_x_along_length'] else g.rot_z(math.pi / 2)
        pose = tag_pose @ g.transform(turn, (0, 0, -self.size[2] / 2))
        distance = np.linalg.norm(tag_pose[:3, 3] - self.mount.base_from_camera[:3, 3])
        relative = self.sigma / tag.side
        covariance = np.diag([(distance * relative) ** 2] * 3 + [(4 * relative) ** 2])
        self._add_mount_error(covariance, pose[:3, 3])
        return Box(TILTED, pose, covariance, 0.3, 0.0, **self._identity(tag.id))

    def _without_overlaps(self, boxes):
        """Two boxes cannot share a place, nor a unique id: keep the better one."""
        kept = []
        for box in sorted(boxes, key=lambda b: (-b.tags, -b.confidence, b.rms)):
            if not any(contains(other, box.centre, self.size) or contains(box, other.centre, self.size)
                       or np.linalg.norm(other.centre - box.centre) < 0.8 * min(self.size)
                       or (box.unique and other.tag_id == box.tag_id) for other in kept):
                kept.append(box)
        return kept


def contains(box, point, size, margin=-0.01):
    local = g.apply(g.inverse(box.pose), point)
    return bool((np.abs(local) < np.array(size) / 2 + margin).all())
