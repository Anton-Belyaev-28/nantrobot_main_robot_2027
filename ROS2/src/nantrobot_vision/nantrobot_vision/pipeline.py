"""From one image to the robot's pose and the boxes. No ROS here, so it runs and tests anywhere."""

from collections import namedtuple

import numpy as np
import yaml

from . import geometry as g
from .boxes import BoxEstimator, contains, outline
from .camera import Mount
from .detector import Detector
from .localizer import Localizer
from .tracker import find_access, Tracker

# robot: RobotPose or None. seen: boxes of this image in base_link. known: tracked boxes in the map,
# or None without a robot pose. obstacles: (N, 3) points on the box outlines in base_link.
Result = namedtuple('Result', 'tags robot seen known obstacles')


class Vision:
    def __init__(self, settings, camera):
        self.settings = settings
        self.camera = camera
        self.mount = Mount(**settings['camera_mount'])
        detector, boxes = settings['detector'], settings['boxes']
        sigma = detector['corner_sigma_px']
        self.detector = Detector(detector['dictionary'], detector['min_side_px'])
        self.localizer = Localizer(settings['arena'], self.mount, sigma)
        self.estimator = BoxEstimator(boxes, settings['arena']['tags'], self.mount, sigma)
        self.size = boxes['size']
        self.tracker = Tracker(settings['tracker'], self.size, boxes['tag_size'], self.mount,
                               detector['min_side_px'], boxes['max_range'])

    @classmethod
    def load(cls, settings_path, camera):
        with open(settings_path, encoding='utf-8') as file:
            return cls(yaml.safe_load(file), camera)

    def process(self, grey, map_from_base=None, carrying=False):
        """Process one image.

        map_from_base is the robot's pose from localization at the time of the image. Without it, the
        pose seen in this image is used, if it is good enough.
        """
        height, width = grey.shape
        self.camera = self.camera.scaled(width, height)
        tags = self.detector.detect(grey, self.camera)
        robot = self.localizer.locate(tags, self.camera.focal)
        seen = self.estimator.estimate(tags, self.camera.focal)
        if carrying:
            seen = [b for b in seen if not self._held(b)]
        if map_from_base is None and robot and \
                robot.covariance[0, 0] + robot.covariance[1, 1] < self.settings['tracker']['max_pose_sigma'] ** 2:
            map_from_base = g.planar(robot.x, robot.y, robot.yaw)

        known, near = None, seen
        if map_from_base is not None:
            base_from_map = g.inverse(map_from_base)
            self.tracker.update([b.moved(map_from_base) for b in seen], map_from_base, self.camera)
            if carrying:
                self.tracker.remove(lambda box: self._held(box.moved(base_from_map)))
            known = self.tracker.boxes()
            find_access(known, self.size, self.settings['robot'], self.settings['arena']['size'])
            remembered = [b.moved(base_from_map) for b in known]
            near = seen + [b for b in remembered if not any(contains(s, b.centre, self.size) for s in seen)]
        find_access(seen, self.size, self.settings['robot'])
        return Result(tags, robot, seen, known, self._obstacles(near))

    def _held(self, box):
        robot = self.settings['robot']
        x, y, _ = box.centre
        return robot['front'] - 0.05 < x < robot['front'] + robot['carrying_offset'] and abs(y) < robot['width'] / 2

    def _obstacles(self, boxes, spacing=0.03):
        points = [np.zeros((0, 3))]
        for box in boxes:
            corners = outline(box, self.size)
            for a, b in zip(corners, np.roll(corners, -1, axis=0)):
                count = max(1, int(np.ceil(np.linalg.norm(b - a) / spacing)))
                line = a + (b - a) * (np.arange(count) / count)[:, None]
                points.append(np.column_stack([line, np.full(count, box.centre[2])]))
        return np.concatenate(points)
