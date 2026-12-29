"""Render what the camera would see of the arena, by casting one ray per pixel."""

import math

import cv2
import numpy as np

from nantrobot_vision import geometry as g
from nantrobot_vision.boxes import LYING, STANDING, upright_pose


def tag_image(dictionary, tag_id, cell=40):
    code = getattr(cv2.aruco, dictionary)
    if hasattr(cv2.aruco, 'generateImageMarker'):
        return cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(code), tag_id, 6 * cell)
    return cv2.aruco.drawMarker(cv2.aruco.Dictionary_get(code), tag_id, 6 * cell)


def lying(x, y, yaw_deg, level=0, tag=13):
    return LYING, upright_pose(LYING, (x, y, 0.055 + 0.11 * level), math.radians(yaw_deg)), tag


def standing(x, y, yaw_deg, tag=13):
    return STANDING, upright_pose(STANDING, (x, y, 0.16), math.radians(yaw_deg)), tag


class Arena:
    """The table, its fixed tags and boxes, in the map frame."""

    def __init__(self, settings, camera, mount, oversample=2):
        self.settings, self.mount, self.camera = settings, mount, camera
        self.shape = (camera.height * oversample, camera.width * oversample)
        big = camera.scaled(camera.width * oversample, camera.height * oversample)
        v, u = np.mgrid[0:self.shape[0], 0:self.shape[1]]
        rays = big.normalize(np.column_stack([u.ravel(), v.ravel()]))
        self.rays = np.column_stack([rays, np.ones(len(rays))]).astype(np.float32).reshape(*self.shape, 3)
        self.big = big
        self.boxes = []
        dictionary = settings['detector']['dictionary']
        self.floor_tags = {i: tag_image(dictionary, i) for i in settings['arena']['tags']}
        self.box_tags = {i: tag_image(dictionary, i) for i in range(50)}

    def render(self, x, y, yaw, brightness=1.0, noise=3.0, blur=0, seed=0, hide=()):
        """Return a grey image. blur is the length of a horizontal motion blur, in pixels."""
        map_from_camera = g.planar(x, y, yaw) @ self.mount.base_from_camera
        depth = np.full(self.shape, np.inf, dtype=np.float32)
        image = np.full(self.shape, 90, dtype=np.float32)
        arena = self.settings['arena']
        w, h = arena['size']
        self._draw(image, depth, map_from_camera, g.transform(np.eye(3), (w / 2, h / 2, 0)), (w, h), None, 0, 150)
        for tag_id, tag in arena['tags'].items():
            if tag_id in hide:
                continue
            pose = g.planar(tag['x'], tag['y'], math.radians(tag['yaw']))
            pose[2, 3] = 1e-4
            size = arena['tag_size']
            self._draw(image, depth, map_from_camera, pose, (size * 1.25, size * 1.25), self.floor_tags[tag_id], size)
        length, width, height = self.settings['boxes']['size']
        turn = np.eye(3) if self.settings['boxes']['tag_x_along_length'] else g.rot_z(-math.pi / 2)
        for _, pose, tag_id in self.boxes:
            for k in range(4):
                face = g.rot_x(k * math.pi / 2)
                extent = (length, width) if self.settings['boxes']['tag_x_along_length'] else (width, length)
                self._draw(image, depth, map_from_camera,
                           pose @ g.transform(face @ turn, face[:, 2] * height / 2), extent,
                           self.box_tags[tag_id], self.settings['boxes']['tag_size'], 185)
            for side in (-1, 1):
                self._draw(image, depth, map_from_camera,
                           pose @ g.transform(g.rot_y(side * math.pi / 2), (side * length / 2, 0, 0)),
                           (height, width), None, 0, 165)
        image = cv2.resize(image, (self.camera.width, self.camera.height),
                           interpolation=cv2.INTER_AREA)
        if blur > 1:
            image = cv2.blur(image, (blur, 1))
        image = cv2.GaussianBlur(image, (0, 0), 0.6) * brightness
        image += np.random.default_rng(seed).normal(0, noise, image.shape)
        return np.clip(image, 0, 255).astype(np.uint8)

    def _draw(self, image, depth, map_from_camera, pose, extent, tag, tag_size, shade=240):
        """Draw a rectangle centred on pose, facing its z axis, with a tag in the middle."""
        local = g.inverse(pose) @ map_from_camera
        origin = local[:3, 3]
        if origin[2] <= 0:
            return
        window = self._window(g.inverse(map_from_camera) @ pose, extent)
        image, depth = image[window], depth[window]
        if not image.size:
            return
        direction = self.rays[window] @ local[:3, :3].T.astype(np.float32)
        with np.errstate(divide='ignore', invalid='ignore'):
            distance = np.where(direction[..., 2] < 0, -origin[2] / direction[..., 2], np.inf)
            x, y = origin[0] + distance * direction[..., 0], origin[1] + distance * direction[..., 1]
        hit = np.nonzero((distance < depth) & (np.abs(x) <= extent[0] / 2) & (np.abs(y) <= extent[1] / 2))
        depth[hit] = distance[hit]
        image[hit] = shade
        if tag is None:
            return
        x, y = x[hit], y[hit]
        label = (np.abs(x) < tag_size * 0.625) & (np.abs(y) < tag_size * 0.625)
        image[hit[0][label], hit[1][label]] = 240
        black = (np.abs(x) < tag_size / 2) & (np.abs(y) < tag_size / 2)
        pixels = tag.shape[0]
        column = ((x[black] / tag_size + 0.5) * pixels).astype(int).clip(0, pixels - 1)
        row = ((0.5 - y[black] / tag_size) * pixels).astype(int).clip(0, pixels - 1)
        image[hit[0][black], hit[1][black]] = 25 + tag[row, column] * 0.84

    def _window(self, camera_from_face, extent):
        """Return the part of the image that the rectangle can cover, to save time."""
        a, b = extent[0] / 2, extent[1] / 2
        edge = np.linspace(-1, 1, 9)
        rim = np.concatenate([[(e * a, s * b, 0), (s * a, e * b, 0)] for e in edge for s in (-1, 1)])
        points = g.apply(camera_from_face, rim)
        # Near the camera plane or far to the side the projection means nothing, so draw everything.
        if (points[:, 2] < 0.02).any() or np.abs(points[:, :2] / points[:, 2:]).max() > 1.6:
            return slice(None), slice(None)
        pixels = self.big.project(points)
        low, high = np.floor(pixels.min(axis=0)).astype(int) - 3, np.ceil(pixels.max(axis=0)).astype(int) + 4
        return slice(max(low[1], 0), max(high[1], 0)), slice(max(low[0], 0), max(high[0], 0))
