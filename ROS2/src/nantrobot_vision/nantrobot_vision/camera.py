"""Camera intrinsics and mounting."""

import math

import cv2
import numpy as np
import yaml

from . import geometry as g


class Camera:
    def __init__(self, width, height, fx, fy, cx, cy, distortion, calibrated=True):
        self.width, self.height = int(width), int(height)
        self.fx, self.fy, self.cx, self.cy = float(fx), float(fy), float(cx), float(cy)
        self.distortion = np.array(distortion, dtype=float)
        self.calibrated = bool(calibrated)
        if not (self.fx > 0 and self.fy > 0 and np.isfinite(self.distortion).all()):
            raise ValueError('The camera intrinsics are invalid')
        self.matrix = np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1]])
        self.focal = math.sqrt(self.fx * self.fy)

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as file:
            return cls(**yaml.safe_load(file))

    def scaled(self, width, height):
        """Return the same camera at another resolution of the same field of view."""
        if (width, height) == (self.width, self.height):
            return self
        sx, sy = width / self.width, height / self.height
        if abs(sx / sy - 1) > 0.01:
            raise ValueError(f'The camera is calibrated at {self.width}x{self.height}, and {width}x{height} '
                             'has another shape, so it shows another field of view')
        # Pixel centres are at whole numbers, so the image edge is at -0.5.
        return Camera(width, height, self.fx * sx, self.fy * sy, (self.cx + 0.5) * sx - 0.5,
                      (self.cy + 0.5) * sy - 0.5, self.distortion, self.calibrated)

    def normalize(self, pixels):
        """Remove the lens distortion: pixels (N, 2) to (x/z, y/z)."""
        pixels = np.asarray(pixels, dtype=float).reshape(-1, 1, 2)
        return cv2.undistortPoints(pixels, self.matrix, self.distortion).reshape(-1, 2)

    def project(self, points):
        """Project points in the optical frame, which must be in front of the camera, to pixels."""
        pixels, _ = cv2.projectPoints(np.asarray(points, dtype=float).reshape(-1, 1, 3), np.zeros(3),
                                      np.zeros(3), self.matrix, self.distortion)
        return pixels.reshape(-1, 2)


class Mount:
    """Where the camera sits on the robot, and how well that is known."""

    def __init__(self, x, y, z, roll, pitch, yaw, angle_sigma=0.5, position_sigma=0.003):
        rotation = (g.rot_z(math.radians(yaw)) @ g.rot_y(math.radians(pitch))
                    @ g.rot_x(math.radians(roll)) @ g.OPTICAL)
        self.base_from_camera = g.transform(rotation, (x, y, z))
        self.camera_from_base = g.inverse(self.base_from_camera)
        self.angle_sigma = math.radians(angle_sigma)
        self.position_sigma = position_sigma
        if z <= 0:
            raise ValueError('camera_mount.z must be positive')
