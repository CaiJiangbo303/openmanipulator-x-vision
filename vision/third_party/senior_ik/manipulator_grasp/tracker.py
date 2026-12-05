"""ROS image adapter. Publishes invalid observations immediately on failures."""
import json

from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformListener

from .geometry import from_pose, load_config, pose_dict
from .perception import CubeEstimator, Stability, model_digest


class Tracker(Node):
    def __init__(self):
        super().__init__('cube_tracker')
        self.declare_parameter('config', '')
        self.c = load_config(self.get_parameter('config').value)
        self.estimator, self.bridge = CubeEstimator(self.c), CvBridge()
        self.stability, self.info = Stability(self.c['perception']), None
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.publisher = self.create_publisher(String, self.c['target_topic'], 10)
        self.pose_publisher = self.create_publisher(PoseStamped, '/grasp/cube_pose', 10)
        self.create_subscription(CameraInfo, self.c['camera_info_topic'], self.on_info, qos_profile_sensor_data)
        self.create_subscription(Image, self.c['image_topic'], self.on_image, qos_profile_sensor_data)

    def on_info(self, msg):
        self.info = msg

    def on_image(self, msg):
        stamp = Time.from_msg(msg.header.stamp)
        result = {'schema_version': 1, 'stamp_ns': stamp.nanoseconds, 'frame_id': self.c['world_frame'],
                  'optical_frame': self.c['optical_frame'], 'model_digest': model_digest(self.c), 'valid': False}
        try:
            age = (self.get_clock().now().nanoseconds-stamp.nanoseconds)*1e-9
            if stamp.nanoseconds <= 0 or not 0 <= age <= self.c['perception']['max_age_s']:
                raise ValueError('Image is stale or from a different clock')
            info = self.info
            if info is None or msg.header.frame_id != self.c['optical_frame'] or info.header.frame_id != msg.header.frame_id:
                raise ValueError('Missing/mismatched optical CameraInfo')
            if (msg.width, msg.height) != (info.width, info.height):
                raise ValueError('CameraInfo resolution differs from image')
            if abs(stamp.nanoseconds-Time.from_msg(info.header.stamp).nanoseconds)*1e-9 > self.c['perception']['max_camera_info_age_s']:
                raise ValueError('CameraInfo is not synchronized to image')
            if info.distortion_model not in ('plumb_bob', 'rational_polynomial'):
                raise ValueError('Unsupported distortion model for OpenCV PnP')
            k = np.array(info.k).reshape(3, 3)
            if k[0, 0] <= 0 or k[1, 1] <= 0:
                raise ValueError('Uncalibrated CameraInfo')
            image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            camera_cube, quality = self.estimator.detect(image, k, info.d)
            # Exact image-time TF; never fall back to latest or time zero.
            tf = self.tf.lookup_transform(self.c['world_frame'], self.c['optical_frame'], stamp, timeout=Duration(seconds=.05)).transform
            world_camera = from_pose({'position_m': [tf.translation.x, tf.translation.y, tf.translation.z],
                                      'quaternion_xyzw': [tf.rotation.x, tf.rotation.y, tf.rotation.z, tf.rotation.w]})
            world_cube = world_camera @ camera_cube
            stable = self.stability.update(world_cube, stamp.nanoseconds)
            result.update(valid=stable, reason='ok' if stable else 'waiting_for_stability', pose=pose_dict(world_cube),
                          camera_pose=pose_dict(world_camera), camera_matrix=k.tolist(), distortion=list(info.d),
                          image_size=[info.width, info.height], quality=quality)
            if stable:
                p = PoseStamped()
                p.header.stamp, p.header.frame_id = msg.header.stamp, self.c['world_frame']
                p.pose.position.x, p.pose.position.y, p.pose.position.z = world_cube[:3, 3].tolist()
                q = result['pose']['quaternion_xyzw']
                p.pose.orientation.x, p.pose.orientation.y, p.pose.orientation.z, p.pose.orientation.w = q
                self.pose_publisher.publish(p)
        except Exception as exc:
            self.stability.reset()
            result.update(valid=False, reason=str(exc))
        self.publisher.publish(String(data=json.dumps(result, allow_nan=False)))


def main(args=None):
    rclpy.init(args=args)
    node = Tracker()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
