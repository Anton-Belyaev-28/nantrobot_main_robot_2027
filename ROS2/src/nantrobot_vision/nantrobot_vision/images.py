"""Grey images from sensor_msgs/Image, without cv_bridge."""

import cv2
import numpy as np

_COLOURS = {'rgb8': (3, cv2.COLOR_RGB2GRAY), 'bgr8': (3, cv2.COLOR_BGR2GRAY),
            'rgba8': (4, cv2.COLOR_RGBA2GRAY), 'bgra8': (4, cv2.COLOR_BGRA2GRAY)}
_YUYV = ('yuv422_yuy2', 'yuyv')


def to_grey(message):
    if message.encoding in _COLOURS:
        channels, code = _COLOURS[message.encoding]
    elif message.encoding in ('mono8', '8UC1'):
        channels, code = 1, None
    elif message.encoding in _YUYV:
        channels, code = 2, None
    else:
        raise ValueError(f'Image encoding {message.encoding} is not supported')
    height, width = message.height, message.width
    if not height or not width or message.step < width * channels or len(message.data) < message.step * height:
        raise ValueError('The image is incomplete')
    rows = np.frombuffer(message.data, np.uint8)[:message.step * height].reshape(height, message.step)
    pixels = rows[:, :width * channels].reshape(height, width, channels)
    if code is not None:
        return cv2.cvtColor(np.ascontiguousarray(pixels), code)
    return np.ascontiguousarray(pixels[:, :, 0])
