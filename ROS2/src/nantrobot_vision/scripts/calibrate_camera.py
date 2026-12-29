#!/usr/bin/env python3
"""Calibrate the camera with a printed chessboard. See the README for the steps."""

import argparse
from pathlib import Path
import sys
import time

import cv2
from nantrobot_vision.calibration import COLUMNS, coverage, find_board, ROWS, solve_intrinsics
import numpy as np
import yaml


def write_board(path, square_mm):
    """Write the chessboard as an SVG in real millimetres, for an A4 sheet on its side."""
    left, top = (297 - (COLUMNS + 1) * square_mm) / 2, (210 - (ROWS + 1) * square_mm) / 2
    if min(left, top) < 8:
        sys.exit('The board does not fit on A4: use smaller squares')
    squares = ''.join(
        f'<rect x="{left + c * square_mm}" y="{top + r * square_mm}" width="{square_mm}" height="{square_mm}"/>'
        for r in range(ROWS + 1) for c in range(COLUMNS + 1) if (r + c) % 2 == 0)
    Path(path).write_text('<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" '
                          f'viewBox="0 0 297 210">{squares}</svg>\n')
    print(f'Wrote {path}. Print it at 100 %, glue it to something flat, and measure a square.')


def capture(folder, topic, count):
    """Save an image each time the board has moved, until there are enough."""
    from nantrobot_vision.images import to_grey
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    start = len(list(folder.glob('*.png')))
    views = []
    last = 0.0

    def on_image(message):
        nonlocal last
        if time.monotonic() - last < 1.0:
            return
        grey = to_grey(message)
        corners = find_board(grey)
        if corners is None or any(np.abs(corners - v).mean() < 0.03 * grey.shape[1] for v in views):
            return
        last = time.monotonic()
        views.append(corners)
        cv2.imwrite(str(folder / f'{start + len(views):03}.png'), grey)
        print(f'{len(views)}/{count}, {coverage(views, grey.shape[1], grey.shape[0]):.0%} of the image covered')

    rclpy.init()
    node = rclpy.create_node('calibrate_camera')
    node.create_subscription(Image, topic, on_image, qos_profile_sensor_data)
    print('Move the board around: every corner of the image, near and far, tilted. Hold still for a second.')
    try:
        while len(views) < count:
            rclpy.spin_once(node)
    except KeyboardInterrupt:
        pass
    rclpy.try_shutdown()


def solve(folder, square_mm, output):
    views, size = [], None
    for path in sorted(Path(folder).glob('*.png')):
        grey = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        size = size or grey.shape
        if grey.shape != size:
            sys.exit(f'{path} has another size than the first image')
        corners = find_board(grey)
        if corners is not None:
            views.append(corners)
    if len(views) < 10:
        sys.exit(f'The board was found in {len(views)} images, and 10 or more are needed')
    height, width = size
    camera, rms = solve_intrinsics(views, square_mm / 1000, width, height)
    covered = coverage(views, width, height)
    print(f'{len(views)} images, error {rms:.2f} px, {covered:.0%} of the image covered')
    if rms > 0.8 or covered < 0.7:
        sys.exit('Not saved: the error must be under 0.8 px and the cover over 70 %. Take more images.')
    Path(output).write_text('# Written by calibrate_camera.py\n' + yaml.safe_dump(camera, sort_keys=False))
    print(f'Wrote {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    board = commands.add_parser('board', help='write the chessboard to print')
    board.add_argument('output')
    board.add_argument('--square', type=float, default=25.0, help='mm')
    take = commands.add_parser('capture', help='save images of the board from the running camera')
    take.add_argument('folder')
    take.add_argument('--topic', default='/vision/camera/image_raw')
    take.add_argument('--count', type=int, default=30)
    work = commands.add_parser('solve', help='compute camera.yaml from the images')
    work.add_argument('folder')
    work.add_argument('output')
    work.add_argument('--square', type=float, required=True, help='measured size of a printed square, mm')
    args = parser.parse_args()
    if args.command == 'board':
        write_board(args.output, args.square)
    elif args.command == 'capture':
        capture(args.folder, args.topic, args.count)
    else:
        solve(args.folder, args.square, args.output)


if __name__ == '__main__':
    main()
