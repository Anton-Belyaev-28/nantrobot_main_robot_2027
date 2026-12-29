import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'test'), str(ROOT / 'scripts')]
from arena_sim import Arena  # noqa: E402
from calibrate_camera import write_board  # noqa: E402
from nantrobot_vision import geometry as g  # noqa: E402
from nantrobot_vision.calibration import (  # noqa: E402
    COLUMNS, coverage, find_board, mount_angles, ROWS, solve_intrinsics, solve_mount)
from nantrobot_vision.camera import Camera, Mount  # noqa: E402
from nantrobot_vision.pipeline import Vision  # noqa: E402


def test_intrinsics_are_recovered():
    truth = Camera(1536, 864, 655, 657, 775, 425, [-0.08, 0.02, 0.0005, -0.0003, 0.0])
    rng = np.random.default_rng(3)
    grid = np.array([[c * 0.025, r * 0.025, 0] for r in range(ROWS) for c in range(COLUMNS)])
    views = []
    while len(views) < 30:
        turn = cv2.Rodrigues(rng.uniform(-0.6, 0.6, 3))[0]
        z = rng.uniform(0.12, 0.4)
        points = (grid - grid.mean(axis=0)) @ turn.T + [rng.uniform(-1.1, 1.1) * z, rng.uniform(-0.6, 0.6) * z, z]
        pixels = truth.project(points)
        if (pixels > 0).all() and (pixels < [1536, 864]).all():
            views.append(pixels + rng.normal(0, 0.1, pixels.shape))
    values, rms = solve_intrinsics(views, 0.025, 1536, 864)
    found = Camera(**values)
    assert rms < 0.3 and coverage(views, 1536, 864) > 0.7
    assert abs(found.fx - 655) < 4 and abs(found.cx - 775) < 4
    inner = np.array([[x, y] for x in (150, 768, 1386) for y in (100, 432, 764)])
    assert np.abs(found.normalize(inner) - truth.normalize(inner)).max() * 655 < 3


def test_printed_board_is_found(tmp_path):
    write_board(tmp_path / 'board.svg', 25)
    text = (tmp_path / 'board.svg').read_text()
    image = np.full((210 * 4, 297 * 4), 255, np.uint8)
    for rect in text.split('<rect ')[1:]:
        x, y, w, h = (float(rect.split(f'{k}="')[1].split('"')[0]) * 4 for k in ('x', 'y', 'width', 'height'))
        image[int(y):int(y + h), int(x):int(x + w)] = 0
    assert find_board(image).shape == (COLUMNS * ROWS, 2)


def test_mount_is_recovered():
    settings = yaml.safe_load((ROOT / 'config/vision.yaml').read_text())
    camera = Camera(1536, 864, 655, 655, 768, 432, [0.0] * 5)
    truth = Mount(0.11, -0.01, 0.285, 1.5, 38, -2)
    arena = Arena(settings, camera, truth)
    vision = Vision(settings, camera)
    images = []
    for x, y, yaw in ((0.2, 0.55, 0), (0.6, 0.15, 90), (0.9, 1.4, 170)):
        tags = vision.detector.detect(arena.render(x, y, math.radians(yaw)), camera)
        images.append((tags, g.planar(x, y, math.radians(yaw))))
    mount, spread = solve_mount(images, vision.localizer.corners, vision.mount.base_from_camera)
    assert np.abs(mount[:3, 3] - [0.11, -0.01, 0.285]).max() < 0.004
    assert np.abs(np.subtract(mount_angles(mount), (1.5, 38, -2))).max() < 0.5
    assert spread[0] < 0.01
    with pytest.raises(ValueError):
        solve_mount([([], np.eye(4))], vision.localizer.corners, vision.mount.base_from_camera)
