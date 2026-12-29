"""Find ArUco tags and their corners in a grey image."""

from collections import namedtuple

import cv2
import numpy as np

# corners: pixels, clockwise from the tag's own top left. rays: the same corners as (x/z, y/z).
Tag = namedtuple('Tag', 'id corners rays side')


class Detector:
    def __init__(self, dictionary, min_side_px):
        self.min_side = min_side_px
        code = getattr(cv2.aruco, dictionary)
        modern = hasattr(cv2.aruco, 'ArucoDetector')  # OpenCV 4.7 and later. Ubuntu 24.04 has 4.6.
        if modern:
            table, parameters = cv2.aruco.getPredefinedDictionary(code), cv2.aruco.DetectorParameters()
        else:
            table, parameters = cv2.aruco.Dictionary_get(code), cv2.aruco.DetectorParameters_create()
        parameters.adaptiveThreshWinSizeMin = 5
        parameters.adaptiveThreshWinSizeMax = 25
        parameters.adaptiveThreshWinSizeStep = 10
        parameters.minMarkerPerimeterRate = 0.02
        if not modern:
            # The white label around a tag is a square too. OpenCV 4.6 keeps only the larger of two
            # squares that are close together, and would lose the tag inside, so both are kept. Later
            # versions try both on their own.
            parameters.minMarkerDistanceRate = 0.005
        # Refined below instead, because this step's fixed window is too wide for small tags.
        parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_NONE
        if modern:
            detector = cv2.aruco.ArucoDetector(table, parameters)
            self._detect = detector.detectMarkers
        else:
            self._detect = lambda image: cv2.aruco.detectMarkers(image, table, parameters=parameters)

    def detect(self, grey, camera):
        found, ids, _ = self._detect(grey)
        tags = []
        if ids is None:
            return tags
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
        for quad, tag_id in self._outermost(found, ids.ravel()):
            corners = quad.reshape(4, 1, 2).astype(np.float32)
            side = float(np.linalg.norm(corners - np.roll(corners, -1, axis=0), axis=2).min())
            if side < self.min_side:
                continue
            # Under one cell of the tag (a sixth of its side), so only one corner is in the window.
            window = int(np.clip(side / 12, 2, 5))
            cv2.cornerSubPix(grey, corners, (window, window), (-1, -1), criteria)
            corners = corners.reshape(4, 2).astype(float)
            tags.append(Tag(int(tag_id), corners, camera.normalize(corners), side))
        return tags

    @staticmethod
    def _outermost(found, ids):
        """A thick tag border can be found twice, by its outer and its inner edge. Keep the outer."""
        kept = []
        for quad, tag_id in sorted(zip(found, ids), key=lambda f: -cv2.contourArea(f[0])):
            centre = quad.reshape(4, 2).mean(axis=0)
            if not any(tag_id == other and cv2.pointPolygonTest(outer.reshape(-1, 1, 2), tuple(map(float, centre)),
                                                                False) >= 0 for outer, other in kept):
                kept.append((quad, tag_id))
        return kept


def tag_corners(size):
    """Corners in the tag's frame (x right, y up, z out of the face), in the detector's order."""
    h = size / 2
    return np.array([[-h, h, 0.0], [h, h, 0.0], [h, -h, 0.0], [-h, -h, 0.0]])
