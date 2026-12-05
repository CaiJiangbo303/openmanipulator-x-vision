import json
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import message_filters

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from cv_bridge import CvBridge

ROOT = Path(__file__).resolve().parents[2]

OUTPUT = ROOT / "targets/target.json"
OUTPUT.unlink(missing_ok=True)

# Calibrated: world <- camera_color_optical_frame
R = np.array([
    [ 0.05748848, -0.76377511,  0.64291730],
    [-0.99797608, -0.02643141,  0.05783711],
    [-0.02718134, -0.64494105, -0.76374879]
])

T = np.array([
    0.240490733,
    0.038758274,
    0.051950796
])

class LocateOnce(Node):

    def __init__(self):

        super().__init__("fixed_grasp_locate_once")

        self.bridge = CvBridge()
        self.result = None
        self.last_error = ""

        qos = qos_profile_sensor_data

        self.rgb = message_filters.Subscriber(
            self, Image,
            "/camera/camera/color/image_raw",
            qos_profile=qos
        )

        self.depth = message_filters.Subscriber(
            self, Image,
            "/camera/camera/aligned_depth_to_color/image_raw",
            qos_profile=qos
        )

        self.info = message_filters.Subscriber(
            self, CameraInfo,
            "/camera/camera/color/camera_info",
            qos_profile=qos
        )

        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.rgb, self.depth, self.info],
            queue_size=15,
            slop=0.04
        )

        self.sync.registerCallback(self.process)

        print("WAITING FOR ONE RGB-D SNAPSHOT")

    def process(self, rgb_msg, depth_msg, info):

        if self.result is not None:
            return

        try:
            self.locate(rgb_msg, depth_msg, info)

        except Exception as e:

            if str(e) != self.last_error:
                print("FRAME REJECTED:", e)
                self.last_error = str(e)

    def locate(self, rgb_msg, depth_msg, info):

        now = self.get_clock().now().nanoseconds

        for msg in (rgb_msg, depth_msg):
            stamp = (
                msg.header.stamp.sec*1000000000
                + msg.header.stamp.nanosec
            )

            age = (now-stamp)/1e9

            assert -0.05 <= age <= 0.35, (
                "STALE RGB-D FRAME"
            )

        frame = "camera_color_optical_frame"

        assert rgb_msg.header.frame_id == frame
        assert depth_msg.header.frame_id == frame
        assert info.header.frame_id == frame

        rgb = self.bridge.imgmsg_to_cv2(
            rgb_msg, "bgr8"
        )

        depth = self.bridge.imgmsg_to_cv2(
            depth_msg, "passthrough"
        ).astype(np.float32)

        if depth_msg.encoding == "16UC1":
            depth *= 0.001

        elif depth_msg.encoding != "32FC1":
            raise ValueError(depth_msg.encoding)

        assert rgb.shape[:2] == depth.shape
        assert depth.shape == (info.height, info.width)

        b, g, r = cv2.split(
            rgb.astype(np.float32)
        )

        # Bright cyan upper surface
        mask = (
            (b > 140) &
            (g > 90) &
            (r < 0.78*g) &
            (b > 0.85*g)
        ).astype(np.uint8)*255

        kernel = np.ones((3,3), np.uint8)

        mask = cv2.morphologyEx(
            mask, cv2.MORPH_OPEN, kernel
        )

        n, labels, stats, centers = (
            cv2.connectedComponentsWithStats(mask)
        )

        assert n > 1, "BLUE OBJECT NOT FOUND"

        best = 1 + np.argmax(
            stats[1:, cv2.CC_STAT_AREA]
        )

        component = (
            labels == best
        ).astype(np.uint8)*255

        area = int(
            stats[best, cv2.CC_STAT_AREA]
        )

        assert area >= 300, "OBJECT TOO SMALL"

        interior = cv2.erode(
            component,
            np.ones((5,5), np.uint8)
        )

        valid = (
            (interior > 0) &
            np.isfinite(depth) &
            (depth > 0.10) &
            (depth < 1.5)
        )

        v, u = np.where(valid)

        assert len(u) >= 100, "NO VALID OBJECT DEPTH"

        z = depth[v, u]

        median_depth = np.median(z)

        keep = np.abs(z-median_depth) < 0.025

        u, v, z = u[keep], v[keep], z[keep]

        assert len(z) >= 100

        K = np.asarray(info.k).reshape(3,3)
        D = np.asarray(info.d, dtype=np.float64)

        pixels = np.column_stack(
            [u, v]
        ).astype(np.float64)

        assert info.distortion_model in (
            "plumb_bob", "rational_polynomial", ""
        )

        rays = cv2.undistortPoints(
            pixels.reshape(-1,1,2),
            K, D if D.size else None
        ).reshape(-1,2)

        points = np.column_stack([
            rays[:,0]*z,
            rays[:,1]*z,
            z
        ])

        camera_xyz = np.median(points, axis=0)

        world_xyz = R @ camera_xyz + T

        x, y, w, h, _ = stats[best]

        overlay = rgb.copy()

        cv2.rectangle(
            overlay,
            (int(x), int(y)),
            (int(x+w), int(y+h)),
            (0,255,0), 2
        )

        cx, cy = int(np.median(u)), int(np.median(v))

        cv2.circle(
            overlay, (cx,cy), 5, (0,0,255), -1
        )

        label = (
            f"XYZ: {world_xyz[0]*1000:.1f}, "
            f"{world_xyz[1]*1000:.1f}, "
            f"{world_xyz[2]*1000:.1f} mm"
        )

        cv2.putText(
            overlay, label, (10,30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (0,255,0), 2
        )

        assert cv2.imwrite(
            str(ROOT/"targets/target_overlay.png"),
            overlay
        )

        # Preserve the same frame for later geometry.
        np.savez_compressed(
            ROOT/"targets/rgbd_snapshot.npz",
            rgb=rgb,
            depth=depth,
            mask=component,
            K=K,
            D=D,
            R=R,
            T=T
        )

        result = {
            "object": "blue block",
            "frame_id": "world",
            "point_type": "visible_top_surface_center",
            "camera_xyz_m": camera_xyz.tolist(),
            "world_xyz_m": world_xyz.tolist(),
            "world_xyz_mm": (world_xyz*1000).tolist(),
            "pixel": [cx,cy],
            "valid_depth_points": int(len(z)),
            "timestamp": time.time(),
            "frozen": True,
            "tracking_required": False,
            "execution_authorized": False
        }

        OUTPUT.write_text(
            json.dumps(result, indent=2)
        )

        self.result = result

        print("\n===== TARGET CAPTURED =====")
        print("PIXEL =", [cx,cy])
        print("VALID DEPTH POINTS =", len(z))
        print("CAMERA XYZ MM =", camera_xyz*1000)
        print("WORLD XYZ MM =", world_xyz*1000)
        print("TARGET SAVED =", OUTPUT)
        print("ONE SHOT LOCALIZATION = PASS")
        print("VISION TRACKING REQUIRED = NO")


rclpy.init()
node = LocateOnce()

try:

    deadline = time.monotonic()+20

    while node.result is None:

        if time.monotonic() > deadline:
            raise RuntimeError("RGB-D CAPTURE TIMEOUT")

        rclpy.spin_once(node, timeout_sec=0.1)

finally:

    node.destroy_node()
    rclpy.try_shutdown()
    print("VISION NODE EXIT")
    print("MOTION REQUESTS = 0")
