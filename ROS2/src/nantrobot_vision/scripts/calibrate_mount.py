#!/usr/bin/env python3
"""Measure where the camera sits on the robot, from images taken at known places on the table."""

import argparse
from pathlib import Path
import sys

from ament_index_python.packages import get_package_share_directory
import cv2
from nantrobot_vision import geometry as g
from nantrobot_vision.calibration import mount_angles, solve_mount
from nantrobot_vision.camera import Camera
from nantrobot_vision.pipeline import Vision
import numpy as np


def main():
    config = Path(get_package_share_directory('nantrobot_vision')) / 'config'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', nargs=4, action='append', required=True, metavar=('FILE', 'X', 'Y', 'YAW'),
                        help='an image and where base_link was: metres and degrees in the map. Repeat it.')
    parser.add_argument('--camera', default=str(config / 'camera.yaml'))
    parser.add_argument('--vision', default=str(config / 'vision.yaml'))
    args = parser.parse_args()
    camera = Camera.load(args.camera)
    if not camera.calibrated:
        sys.exit('Calibrate the camera first')
    vision = Vision.load(args.vision, camera)
    images = []
    for path, x, y, yaw in args.image:
        grey = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if grey is None:
            sys.exit(f'Cannot read {path}')
        tags = vision.detector.detect(grey, camera.scaled(grey.shape[1], grey.shape[0]))
        images.append((tags, g.planar(float(x), float(y), np.radians(float(yaw)))))
    try:
        mount, (distance, angle) = solve_mount(images, vision.localizer.corners, vision.mount.base_from_camera)
    except ValueError as error:
        sys.exit(str(error))
    print(f'The images agree within {distance * 1000:.1f} mm and {angle:.2f} degrees. For vision.yaml:\n')
    print('camera_mount:')
    for name, value in zip(('x', 'y', 'z'), mount[:3, 3]):
        print(f'  {name}: {value:.4f}')
    for name, value in zip(('roll', 'pitch', 'yaw'), mount_angles(mount)):
        print(f'  {name}: {value:.2f}')


if __name__ == '__main__':
    main()
