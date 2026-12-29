"""The node, started through its launch file, fed with rendered images."""

import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from diagnostic_msgs.msg import DiagnosticArray
from domain_coordinator import domain_id
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
import numpy as np
import pytest
import rclpy
from rclpy.duration import Duration
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import CompressedImage, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool
from tf2_ros import Buffer, TransformBroadcaster, TransformListener
from vision_msgs.msg import Detection3DArray
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'test')]
from arena_sim import Arena, lying  # noqa: E402
from nantrobot_vision.camera import Camera, Mount  # noqa: E402


class Harness:
    def __init__(self, node, process):
        self.node, self.process = node, process
        self.images = node.create_publisher(Image, '/vision/camera/image_raw', 1)
        self.tf = TransformBroadcaster(node)
        self.last, self.count = {}, {}
        for topic, kind in (('/vision/pose', PoseWithCovarianceStamped), ('/vision/boxes', Detection3DArray),
                            ('/vision/detections', Detection3DArray), ('/objects/points', PointCloud2),
                            ('/vision/debug/compressed', CompressedImage), ('/diagnostics', DiagnosticArray)):
            node.create_subscription(kind, topic, lambda m, t=topic: self._store(t, m), 10)

    def _store(self, topic, message):
        self.last[topic] = message
        self.count[topic] = self.count.get(topic, 0) + 1

    def feed(self, grey, wanted, pose=None, timeout=20, colour=True, lag=0.0):
        """Send the image at 10 Hz until wanted() holds."""
        self.last.clear()
        self.count.clear()
        deadline = time.monotonic() + timeout
        while not wanted():
            assert self.process.poll() is None, 'The launch exited'
            assert time.monotonic() < deadline, f'Timed out, got {self.count}'
            message = Image(height=grey.shape[0], width=grey.shape[1])
            message.header.stamp = self.node.get_clock().now().to_msg()
            message.encoding = 'rgb8' if colour else 'mono8'
            message.step = grey.shape[1] * (3 if colour else 1)
            message.data = (np.repeat(grey[:, :, None], 3, axis=2) if colour else grey).tobytes()
            if pose:
                transform = TransformStamped()
                stamp = self.node.get_clock().now() - Duration(seconds=lag)
                transform.header.stamp = stamp.to_msg()
                transform.header.frame_id, transform.child_frame_id = 'map', 'base_link'
                transform.transform.translation.x, transform.transform.translation.y = pose[:2]
                transform.transform.rotation.z = math.sin(pose[2] / 2)
                transform.transform.rotation.w = math.cos(pose[2] / 2)
                self.tf.sendTransform(transform)
            self.images.publish(message)
            end = time.monotonic() + 0.1
            while time.monotonic() < end:
                rclpy.spin_once(self.node, timeout_sec=0.02)


@pytest.fixture(scope='module')
def arena():
    settings = yaml.safe_load((ROOT / 'config/vision.yaml').read_text())
    camera = Camera.load(ROOT / 'config/camera.yaml').scaled(1536, 864)
    return Arena(settings, camera, Mount(**settings['camera_mount']))


@pytest.fixture(scope='module')
def vision():
    with domain_id() as domain:
        environment = dict(os.environ, ROS_DOMAIN_ID=str(domain), ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
        os.environ.update(environment)
        process = subprocess.Popen(
            ['ros2', 'launch', 'nantrobot_vision', 'vision.launch.xml', 'use_camera:=false'],
            start_new_session=True, env=environment)
        rclpy.init()
        node = rclpy.create_node('test_vision')
        try:
            yield Harness(node, process)
        finally:
            node.destroy_node()
            rclpy.shutdown()
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def test_pose_boxes_and_points(vision, arena):
    arena.boxes = [lying(0.85, 0.25, 30)]
    image = arena.render(0.2, 0.55, 0.0)
    vision.feed(image, lambda: vision.last.get('/vision/boxes') and vision.last['/vision/boxes'].detections
                and '/vision/debug/compressed' in vision.last and '/diagnostics' in vision.last)
    pose = vision.last['/vision/pose']
    assert pose.header.frame_id == 'map'
    assert math.hypot(pose.pose.pose.position.x - 0.2, pose.pose.pose.position.y - 0.55) < 0.01
    boxes = vision.last['/vision/boxes']
    assert boxes.header.frame_id == 'map' and len(boxes.detections) == 1
    centre = boxes.detections[0].bbox.center.position
    assert math.dist((centre.x, centre.y, centre.z), (0.85, 0.25, 0.055)) < 0.015
    names = [r.hypothesis.class_id for r in boxes.detections[0].results]
    assert names[0] == 'lying' and 'free:top' in names
    seen = vision.last['/vision/detections']
    assert seen.header.frame_id == 'base_link'
    assert math.dist((seen.detections[0].bbox.center.position.x, seen.detections[0].bbox.center.position.y),
                     (0.65, -0.30)) < 0.015
    cloud = vision.last['/objects/points']
    points = point_cloud2.read_points_numpy(cloud)
    assert cloud.header.frame_id == 'base_link' and len(points) > 4
    assert np.linalg.norm(points[:, :2] - [0.65, -0.30], axis=1).max() < 0.19
    assert any(s.name == 'vision' and s.message == 'Camera not calibrated' for s in vision.last['/diagnostics'].status)


def test_clear_view_still_publishes_and_a_dead_camera_does_not(vision, arena):
    arena.boxes = []
    image = arena.render(0.3, 0.55, math.pi, hide=(20, 21, 22, 23))
    vision.feed(image, lambda: vision.count.get('/objects/points', 0) > 8, pose=(0.3, 0.55, math.pi), colour=False)
    vision.feed(image, lambda: vision.count.get('/objects/points', 0) > 2, pose=(1.5, 1.8, 0.0))
    assert '/vision/pose' not in vision.last
    for _ in range(10):
        rclpy.spin_once(vision.node, timeout_sec=0.05)
    vision.count.clear()
    end = time.monotonic() + 1.0
    while time.monotonic() < end:
        rclpy.spin_once(vision.node, timeout_sec=0.05)
    assert '/objects/points' not in vision.count


def test_localization_places_boxes_without_fixed_tags(vision, arena):
    arena.boxes = [lying(1.3, 1.3, 100)]
    image = arena.render(0.7, 1.35, 0.0, hide=(20, 21, 22, 23))
    vision.feed(image, lambda: any(
        math.dist((d.bbox.center.position.x, d.bbox.center.position.y), (1.3, 1.3)) < 0.015
        for d in getattr(vision.last.get('/vision/boxes'), 'detections', [])), pose=(0.7, 1.35, 0.0))


def test_held_box_leaves_the_points(vision, arena):
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    carrying = vision.node.create_publisher(Bool, '/strategy/carrying_box', latched)
    arena.boxes = [lying(0.3 + 0.38, 0.6, 0)]
    image = arena.render(0.3, 0.6, 0.0)

    def points():
        cloud = vision.last.get('/objects/points')
        return cloud is not None and not np.isnan(point_cloud2.read_points_numpy(cloud)).any()
    vision.feed(image, points, pose=(0.3, 0.6, 0.0))
    carrying.publish(Bool(data=True))
    vision.feed(image, lambda: '/objects/points' in vision.last and not points(), pose=(0.3, 0.6, 0.0))
    carrying.publish(Bool(data=False))


def test_late_localization_is_used_and_old_localization_is_not(vision, arena):
    arena.boxes = [lying(1.3, 1.3, 100)]
    image = arena.render(0.7, 1.35, 0.0, hide=(20, 21, 22, 23))
    vision.feed(image, lambda: '/vision/boxes' in vision.last, pose=(0.7, 1.35, 0.0), lag=0.06)
    vision.feed(image, lambda: vision.count.get('/vision/detections', 0) > 8)
    vision.feed(image, lambda: vision.count.get('/vision/detections', 0) > 3)
    assert '/vision/boxes' not in vision.last


def test_camera_frame(vision, arena):
    buffer = Buffer()
    TransformListener(buffer, vision.node)
    deadline = time.monotonic() + 5
    while not buffer.can_transform('base_link', 'camera_optical_frame', rclpy.time.Time()):
        assert time.monotonic() < deadline
        rclpy.spin_once(vision.node, timeout_sec=0.05)
    place = buffer.lookup_transform('base_link', 'camera_optical_frame', rclpy.time.Time()).transform.translation
    assert np.allclose((place.x, place.y, place.z), arena.mount.base_from_camera[:3, 3])


def test_wrong_image_does_not_stop_the_node(vision, arena):
    vision.last.clear()
    vision.count.clear()
    odd = Image(height=480, width=640, encoding='mono8', step=640, data=bytes(640 * 480))
    for _ in range(5):
        vision.images.publish(odd)
        rclpy.spin_once(vision.node, timeout_sec=0.05)
    assert '/objects/points' not in vision.count
    arena.boxes = []
    vision.feed(arena.render(0.2, 0.55, 0.0), lambda: '/vision/pose' in vision.last)
