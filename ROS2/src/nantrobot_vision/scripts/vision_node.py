#!/usr/bin/env python3
"""ROS side of the vision: images in, robot pose, boxes and obstacle points out."""

import math
from pathlib import Path
import time

from ament_index_python.packages import get_package_share_directory
import cv2
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from geometry_msgs.msg import PoseWithCovarianceStamped, TransformStamped
from nantrobot_vision import geometry as g
from nantrobot_vision.boxes import outline
from nantrobot_vision.camera import Camera
from nantrobot_vision.images import to_grey
from nantrobot_vision.pipeline import Vision
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import CompressedImage, Image, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, Header
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformException, TransformListener
from vision_msgs.msg import Detection3D, Detection3DArray, ObjectHypothesisWithPose


class VisionNode(Node):
    def __init__(self):
        super().__init__('vision')
        config = Path(get_package_share_directory('nantrobot_vision')) / 'config'
        settings = self.declare_parameter('vision_config', str(config / 'vision.yaml')).value
        camera = self.declare_parameter('camera_config', str(config / 'camera.yaml')).value
        # How far localization's latest pose may lag behind an image and still be used for it.
        self.tf_tolerance = self.declare_parameter('tf_tolerance', 0.1).value
        self.vision = Vision.load(settings, Camera.load(camera))
        if not self.vision.camera.calibrated:
            self.get_logger().warning(f'The camera is not calibrated ({camera}): positions are approximate')

        self.carrying = False
        self.durations, self.last_result = [], None
        self.tf = Buffer()
        self.tf_listener = TransformListener(self.tf, self)
        self.static_tf = StaticTransformBroadcaster(self)
        self._publish_mount()

        self.pose_pub = self.create_publisher(PoseWithCovarianceStamped, '/vision/pose', 1)
        self.boxes_pub = self.create_publisher(Detection3DArray, '/vision/boxes', 1)
        self.detections_pub = self.create_publisher(Detection3DArray, '/vision/detections', 1)
        self.points_pub = self.create_publisher(PointCloud2, '/objects/points', 1)
        self.debug_pub = self.create_publisher(CompressedImage, '/vision/debug/compressed', 1)
        self.diagnostics_pub = self.create_publisher(DiagnosticArray, '/diagnostics', 1)

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(Bool, '/strategy/carrying_box', self._on_carrying, latched)
        # Depth 1: when a frame takes too long, the next one processed is the newest.
        newest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Image, 'image', self._on_image, newest)
        self.create_timer(1.0, self._publish_diagnostics)

    def _publish_mount(self):
        pose = self.vision.mount.base_from_camera
        message = TransformStamped()
        message.header.stamp = self.get_clock().now().to_msg()
        message.header.frame_id, message.child_frame_id = 'base_link', 'camera_optical_frame'
        t, r = message.transform.translation, message.transform.rotation
        t.x, t.y, t.z = (float(v) for v in pose[:3, 3])
        r.x, r.y, r.z, r.w = g.quaternion(pose[:3, :3])
        self.static_tf.sendTransform(message)

    def _on_carrying(self, message):
        self.carrying = bool(message.data)

    def _localization_pose(self, stamp):
        """map from base_link at the time of the image, or None."""
        when = Time.from_msg(stamp)
        try:
            try:
                found = self.tf.lookup_transform('map', 'base_link', when)
            except TransformException:
                found = self.tf.lookup_transform('map', 'base_link', Time())
                age = when - Time.from_msg(found.header.stamp)
                if abs(age.nanoseconds) > self.tf_tolerance * 1e9:
                    return None
        except TransformException:
            return None
        t, r = found.transform.translation, found.transform.rotation
        yaw = g.yaw_of(g.from_quaternion(r.x, r.y, r.z, r.w))
        return g.planar(t.x, t.y, yaw)

    def _on_image(self, message):
        start = time.monotonic()
        try:
            grey = to_grey(message)
            result = self.vision.process(grey, self._localization_pose(message.header.stamp), self.carrying)
        except (ValueError, cv2.error, np.linalg.LinAlgError) as error:
            # Nothing is published, so the collision monitor stops the robot instead of trusting old points.
            self.get_logger().error(f'Image dropped: {error}', throttle_duration_sec=2.0)
            return
        stamp = message.header.stamp
        base = Header(stamp=stamp, frame_id='base_link')
        # With no box in sight, one NaN point says that the camera works. An empty cloud is not safe to
        # read for every consumer, and silence means that the camera failed.
        points = result.obstacles if len(result.obstacles) else np.full((1, 3), np.nan)
        cloud = point_cloud2.create_cloud_xyz32(base, points.astype(np.float32))
        cloud.is_dense = bool(len(result.obstacles))
        self.points_pub.publish(cloud)
        self.detections_pub.publish(self._detections(base, result.seen))
        if result.robot:
            self.pose_pub.publish(self._pose(stamp, result.robot))
        if result.known is not None:
            self.boxes_pub.publish(self._detections(Header(stamp=stamp, frame_id='map'), result.known))
        if self.debug_pub.get_subscription_count():
            self._publish_debug(grey, stamp, result)
        self.last_result = result
        self.durations.append(time.monotonic() - start)

    def _pose(self, stamp, robot):
        message = PoseWithCovarianceStamped()
        message.header.stamp, message.header.frame_id = stamp, 'map'
        pose = message.pose.pose
        pose.position.x, pose.position.y = robot.x, robot.y
        pose.orientation.z, pose.orientation.w = math.sin(robot.yaw / 2), math.cos(robot.yaw / 2)
        covariance = np.diag([0.0, 0.0, 1e-6, 1e-6, 1e-6, 0.0])
        covariance[np.ix_([0, 1, 5], [0, 1, 5])] = robot.covariance
        message.pose.covariance = covariance.ravel().tolist()
        return message

    def _detections(self, header, boxes):
        message = Detection3DArray(header=header)
        for box in boxes:
            detection = Detection3D(header=header, id=box.id)
            best = ObjectHypothesisWithPose()
            best.hypothesis.class_id, best.hypothesis.score = box.kind, float(box.confidence)
            pose = best.pose.pose
            pose.position.x, pose.position.y, pose.position.z = (float(v) for v in box.centre)
            q = pose.orientation
            q.x, q.y, q.z, q.w = g.quaternion(box.pose[:3, :3])
            covariance = np.diag([0.0, 0.0, 0.0, 1e-4, 1e-4, 0.0])
            covariance[np.ix_([0, 1, 2, 5], [0, 1, 2, 5])] = box.covariance
            best.pose.covariance = covariance.ravel().tolist()
            detection.results.append(best)
            for side, free in box.access.items():
                if free:
                    extra = ObjectHypothesisWithPose()
                    extra.hypothesis.class_id, extra.hypothesis.score = f'free:{side}', 1.0
                    extra.pose = best.pose
                    detection.results.append(extra)
            detection.bbox.center = pose
            size = detection.bbox.size
            size.x, size.y, size.z = (float(v) for v in self.vision.size)
            message.detections.append(detection)
        return message

    def _publish_debug(self, grey, stamp, result):
        image = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
        for tag in result.tags:
            cv2.polylines(image, [np.int32(tag.corners.round())], True, (0, 255, 0), 2)
            cv2.putText(image, str(tag.id), tuple(int(v) for v in tag.corners[0]), 0, 0.6, (0, 200, 255), 2)
        for box in result.seen:
            shape = outline(box, self.vision.size)
            corners = np.column_stack([shape, np.full(len(shape), box.centre[2])])
            points = g.apply(self.vision.mount.camera_from_base, corners)
            if (points[:, 2] > 0.05).all():
                cv2.polylines(image, [np.int32(self.vision.camera.project(points).round())], True, (255, 100, 0), 2)
        text = f'x {result.robot.x:.3f} y {result.robot.y:.3f} yaw {math.degrees(result.robot.yaw):.1f}' \
            if result.robot else 'no fixed tag'
        cv2.putText(image, text, (10, 30), 0, 0.9, (0, 0, 255), 2)
        message = CompressedImage(format='jpeg')
        message.header.stamp, message.header.frame_id = stamp, 'camera_optical_frame'
        message.data = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
        self.debug_pub.publish(message)

    def _publish_diagnostics(self):
        durations, self.durations = self.durations, []
        status = DiagnosticStatus(name='vision', hardware_id='camera')
        if not durations:
            status.level, status.message = DiagnosticStatus.ERROR, 'No images'
        elif not self.vision.camera.calibrated:
            status.level, status.message = DiagnosticStatus.WARN, 'Camera not calibrated'
        else:
            status.level, status.message = DiagnosticStatus.OK, 'Running'
        values = {'images per second': len(durations)}
        if durations:
            values['processing time max (ms)'] = round(max(durations) * 1000)
            values['tags'] = len(self.last_result.tags)
            values['boxes'] = len(self.last_result.seen)
            values['sees a fixed tag'] = self.last_result.robot is not None
        status.values = [KeyValue(key=k, value=str(v)) for k, v in values.items()]
        message = DiagnosticArray(status=[status])
        message.header.stamp = self.get_clock().now().to_msg()
        self.diagnostics_pub.publish(message)


def main():
    rclpy.init()
    node = VisionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
