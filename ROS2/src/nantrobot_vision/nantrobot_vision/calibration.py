"""Solve the camera's intrinsics and its mounting on the robot."""

import cv2
import numpy as np

from . import geometry as g

COLUMNS, ROWS = 9, 6  # inner corners of the chessboard


def find_board(grey):
    """Return the inner corners (N, 2), or None when the whole board is not in the image."""
    found, corners = cv2.findChessboardCornersSB(grey, (COLUMNS, ROWS), flags=cv2.CALIB_CB_NORMALIZE_IMAGE)
    return corners.reshape(-1, 2) if found else None


def solve_intrinsics(views, square, width, height):
    """Return a dict for camera.yaml and the RMS error in pixels.

    The rational model has three more terms than the usual one, which a 102 degree lens needs.
    """
    board = np.zeros((COLUMNS * ROWS, 3), np.float32)
    board[:, :2] = np.mgrid[0:COLUMNS, 0:ROWS].T.reshape(-1, 2) * square
    guess = np.array([[0.43 * width, 0, width / 2], [0, 0.43 * width, height / 2], [0, 0, 1]])
    rms, matrix, distortion, _, _ = cv2.calibrateCamera(
        [board] * len(views), [np.float32(v).reshape(-1, 1, 2) for v in views], (width, height), guess, None,
        flags=cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_RATIONAL_MODEL)
    return {'calibrated': True, 'width': int(width), 'height': int(height),
            'fx': float(matrix[0, 0]), 'fy': float(matrix[1, 1]),
            'cx': float(matrix[0, 2]), 'cy': float(matrix[1, 2]),
            'distortion': [float(v) for v in distortion.ravel()[:8]]}, float(rms)


def coverage(views, width, height):
    """Fraction of a 6x4 grid over the image that holds board corners."""
    cells = np.concatenate(views) / [width, height] * [6, 4]
    return len({tuple(c) for c in cells.astype(int)}) / 24


def solve_mount(images, corners, nominal):
    """Return base_link from camera, averaged over the images, and the spread (m, degrees).

    images is a list of (tags, map_from_base). corners maps a fixed tag's id to its corners in the
    map. nominal is the present mounting, which decides between the two solutions of a flat target.
    """
    mounts = []
    for tags, map_from_base in images:
        known = [t for t in tags if t.id in corners]
        if not known:
            continue
        world = np.concatenate([corners[t.id] for t in known])
        rays = np.concatenate([t.rays for t in known]).reshape(-1, 1, 2)
        found = cv2.solvePnPGeneric(world, rays, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
        options = []
        for rvec, tvec in zip(found[1], found[2]):
            rvec, tvec = cv2.solvePnPRefineLM(world, rays, np.eye(3), None, rvec, tvec)
            camera_from_map = g.transform(cv2.Rodrigues(rvec)[0], tvec.ravel())
            options.append(g.inverse(camera_from_map @ map_from_base))
        mounts.append(min(options, key=lambda m: _angle(m, nominal)))
    if not mounts:
        raise ValueError('No image shows a fixed tag')
    u, _, vt = np.linalg.svd(np.sum([m[:3, :3] for m in mounts], axis=0))
    mean = g.transform(u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt, np.mean([m[:3, 3] for m in mounts], axis=0))
    spread = (max(np.linalg.norm(m[:3, 3] - mean[:3, 3]) for m in mounts), max(_angle(m, mean) for m in mounts))
    return mean, spread


def _angle(a, b):
    cosine = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))


def mount_angles(base_from_camera):
    """Return roll, pitch and yaw in degrees, as in vision.yaml."""
    m = base_from_camera[:3, :3] @ g.OPTICAL.T
    return (float(np.degrees(np.arctan2(m[2, 1], m[2, 2]))), float(np.degrees(-np.arcsin(np.clip(m[2, 0], -1, 1)))),
            float(np.degrees(np.arctan2(m[1, 0], m[0, 0]))))
