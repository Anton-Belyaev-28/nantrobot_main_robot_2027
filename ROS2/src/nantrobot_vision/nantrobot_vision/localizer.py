"""Robot pose on the table from the fixed tags.

The robot drives on a flat floor, so only x, y and yaw are unknown. Solving for those three with
every visible tag at once avoids the two-fold ambiguity of a free 6-DOF pose of a single flat tag.
"""

from collections import namedtuple
import math

import numpy as np

from . import geometry as g
from .detector import tag_corners

# covariance is over (x, y, yaw).
RobotPose = namedtuple('RobotPose', 'x y yaw covariance rms tag_ids')


class Localizer:
    def __init__(self, arena, mount, corner_sigma_px):
        self.size = arena['size']
        self.max_rms = arena['max_rms_px']
        self.mount = mount
        self.sigma = corner_sigma_px
        self.corners = {
            int(tag_id): g.apply(g.planar(t['x'], t['y'], math.radians(t['yaw'])), tag_corners(arena['tag_size']))
            for tag_id, t in arena['tags'].items()}

    def locate(self, tags, focal):
        """Return a RobotPose, or None without a trustworthy fit."""
        known = [t for t in tags if t.id in self.corners]
        ids = [t.id for t in known]
        known = [t for t in known if ids.count(t.id) == 1]
        if not known:
            return None
        pose = self._solve(known, focal)
        if pose is None and len(known) > 2:
            # One bad tag must not cost the pose: retry without each and keep the best fit.
            subsets = [[t for t in known if t is not bad] for bad in known]
            poses = [p for p in (self._solve(s, focal) for s in subsets) if p]
            pose = min(poses, key=lambda p: p.rms, default=None)
        return pose

    def _solve(self, tags, focal):
        world = np.concatenate([self.corners[t.id] for t in tags])
        rays = np.concatenate([t.rays for t in tags])
        start = self._from_floor(world, rays, self.mount.base_from_camera)
        if start is None:
            return None
        state, jacobian, residual = self._refine(start, world, rays, focal)
        rms = math.sqrt(np.mean(residual ** 2) * 2)
        x, y, yaw = state
        if not (rms <= self.max_rms and 0 <= x <= self.size[0] and 0 <= y <= self.size[1]):
            return None
        sigma = max(self.sigma, rms / math.sqrt(2))
        covariance = np.linalg.inv(jacobian.T @ jacobian) * sigma ** 2
        covariance += self._mount_covariance(start, world, rays)
        return RobotPose(float(x), float(y), g.wrap(float(yaw)), covariance, rms, [t.id for t in tags])

    @staticmethod
    def _from_floor(world, rays, base_from_camera):
        """Drop the corners on the floor of the robot frame, then fit the planar motion to the map."""
        directions = np.column_stack([rays, np.ones(len(rays))]) @ base_from_camera[:3, :3].T
        if (directions[:, 2] > -1e-3).any():
            return None  # at or above the horizon, so not on the floor
        origin = base_from_camera[:3, 3]
        floor = origin[:2] - directions[:, :2] * (origin[2] / directions[:, 2:])
        a, b = floor - floor.mean(axis=0), world[:, :2] - world[:, :2].mean(axis=0)
        yaw = math.atan2(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]), np.sum(a * b))
        x, y = world[:, :2].mean(axis=0) - g.rot_z(yaw)[:2, :2] @ floor.mean(axis=0)
        return np.array([x, y, yaw])

    def _refine(self, state, world, rays, focal):
        rotation, offset = self.mount.camera_from_base[:3, :3], self.mount.camera_from_base[:3, 3]
        for _ in range(8):
            x, y, yaw = state
            c, s = math.cos(yaw), math.sin(yaw)
            dx, dy = world[:, 0] - x, world[:, 1] - y
            zeros = np.zeros(len(world))
            base = np.column_stack([c * dx + s * dy, -s * dx + c * dy, zeros])
            points = base @ rotation.T + offset
            depth = np.maximum(points[:, 2:], 1e-6)
            image = points[:, :2] / depth
            residual = (image - rays).ravel() * focal
            derivatives = np.stack([
                np.broadcast_to([-c, s, 0.0], base.shape),
                np.broadcast_to([-s, -c, 0.0], base.shape),
                np.column_stack([base[:, 1], -base[:, 0], zeros])], axis=2)
            derivatives = np.einsum('ij,njk->nik', rotation, derivatives)
            jacobian = (derivatives[:, :2] - image[:, :, None] * derivatives[:, 2:]) / depth[:, :, None]
            jacobian = jacobian.reshape(-1, 3) * focal
            step = np.linalg.lstsq(jacobian, -residual, rcond=None)[0]
            if np.abs(step).max() < 1e-7:
                break
            state = state + step
        return state, jacobian, residual

    def _mount_covariance(self, start, world, rays):
        """How far a small error in the camera's mounting moves the pose."""
        covariance = np.zeros((3, 3))
        nominal = self.mount.base_from_camera
        nudges = [g.transform(r(self.mount.angle_sigma) @ nominal[:3, :3], nominal[:3, 3])
                  for r in (g.rot_x, g.rot_y, g.rot_z)]
        nudges += [g.transform(nominal[:3, :3], nominal[:3, 3] + axis * self.mount.position_sigma)
                   for axis in np.eye(3)]
        for nudged in nudges:
            moved = self._from_floor(world, rays, nudged)
            if moved is None:
                return np.diag([1.0, 1.0, 1.0])
            change = moved - start
            change[2] = g.wrap(change[2])
            covariance += np.outer(change, change)
        return covariance
