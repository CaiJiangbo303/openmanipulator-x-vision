
import time
import json
import cv2
import numpy as np
import rclpy
import message_filters

from collections import deque
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image, CameraInfo
from vision_msgs.msg import (
    Detection2DArray,
    Detection3DArray,
    Detection3D,
    ObjectHypothesisWithPose
)
from std_msgs.msg import String
from cv_bridge import CvBridge

cv2.setNumThreads(1)
R = np.array([[0.05748848, -0.76377511, 0.6429173], [-0.99797608, -0.02643141, 0.05783711], [-0.02718134, -0.64494105, -0.76374879]])
T = np.array([0.240490733, 0.038758274, 0.051950796])


_RAY_CACHE = {}

def cached_rays(depth,K,D):

    K = np.asarray(K,dtype=np.float64)
    D = np.asarray(D,dtype=np.float64)

    key = (
        depth.shape,
        K.tobytes(),
        D.tobytes()
    )

    if key not in _RAY_CACHE:

        vv,uu = np.indices(depth.shape)

        pixels = np.column_stack([
            uu.ravel(),vv.ravel()
        ]).astype(np.float64)

        rays = cv2.undistortPoints(
            pixels.reshape(-1,1,2),
            K,D if D.size else None
        ).reshape(*depth.shape,2)

        _RAY_CACHE.clear()
        _RAY_CACHE[key] = rays

        print("CAMERA RAY CACHE = READY")

    return _RAY_CACHE[key]

def build_geometry(data,target):
    depth = data['depth']
    mask = data['mask']
    K = data['K']
    D = data['D']
    R = data['R']
    T = data['T']

    valid = (
        np.isfinite(depth)
        & (depth > .10)
        & (depth < 1.5)
    )

    # Full resolution for the object.
    # Quarter resolution for the background.
    sample_mask = np.zeros(
        depth.shape,dtype=bool
    )

    sample_mask[::2,::2] = True

    valid &= (
        (mask > 0) | sample_mask
    )

    v,u = np.where(valid)

    z = depth[v,u]

    rays = cached_rays(depth,K,D)[v,u]

    camera = np.column_stack([
        rays[:,0]*z,
        rays[:,1]*z,
        z
    ])

    world = camera @ R.T + T

    reference = np.asarray(target['world_xyz_m'])
    rng = np.random.default_rng(42)


    def fit_plane(points):

        assert len(points)>=100

        sample = points[
            rng.choice(
                len(points),
                min(len(points),5000),
                replace=False
            )
        ]

        ids = rng.integers(
            0,len(sample),
            size=(180,3)
        )

        p0 = sample[ids[:,0]]
        p1 = sample[ids[:,1]]
        p2 = sample[ids[:,2]]

        normals = np.cross(
            p1-p0,p2-p0
        )

        keep = abs(normals[:,2]) > 1e-10

        normals = normals[keep]
        p0 = p0[keep]

        assert len(normals)>0, "NO PLANE CANDIDATES"

        ab = -normals[:,:2]/normals[:,2,None]

        c = (
            p0[:,2]
            - np.sum(ab*p0[:,:2],axis=1)
        )

        coeffs = np.column_stack([ab,c])

        coeffs = coeffs[
            np.all(np.isfinite(coeffs),axis=1)
            & (np.linalg.norm(ab,axis=1)<=.35)
        ]

        assert len(coeffs)>0, "PLANE NOT FOUND"

        A = np.column_stack([
            sample[:,0],
            sample[:,1],
            np.ones(len(sample))
        ])

        best = None
        best_count = 0

        for i in range(0,len(coeffs),32):

            batch = coeffs[i:i+32]

            errors = np.abs(
                A @ batch.T
                - sample[:,2,None]
            )

            scores = np.count_nonzero(
                errors < .003,
                axis=0
            )

            j = int(np.argmax(scores))

            if scores[j]>best_count:

                best_count = scores[j]
                best = batch[j]

        assert best is not None

        A = np.column_stack([
            points[:,0],
            points[:,1],
            np.ones(len(points))
        ])

        inliers = (
            np.abs(
                A @ best-points[:,2]
            ) < .003
        )

        assert inliers.sum()>=100

        coeff = np.linalg.lstsq(
            A[inliers],
            points[inliers,2],
            rcond=None
        )[0]

        rmse = np.sqrt(np.mean(
            (
                A[inliers] @ coeff
                - points[inliers,2]
            )**2
        ))

        return coeff,points[inliers],rmse

    interior = cv2.erode(mask, np.ones((5, 5), np.uint8))
    object_points = world[interior[v,u] > 0]

    clipped_points = object_points[
        np.linalg.norm(
            object_points-reference,axis=1
        ) < .05
    ]

    top_points = object_points

    assert len(top_points)>=100, "NO OBJECT CLOUD"

    now = time.monotonic()

    if now-getattr(build_geometry,"last_cloud_log",0.)>=1.:

        build_geometry.last_cloud_log = now

        print(
            "OBJECT CLOUD =",len(object_points),
            "OLD CLIPPED =",len(clipped_points),
            "Z PERCENTILES MM =",
            np.round(
                np.percentile(
                    top_points[:,2],
                    [5,50,90,95,99]
                )*1000,2
            ),
            flush=True
        )

    # V7: search horizontal top surfaces using height bands.
    assert len(top_points) >= 100, "INSUFFICIENT TOP CLOUD"

    upper = np.percentile(top_points[:, 2], 95)

    regions = [
        top_points,
        top_points[top_points[:, 2] >= upper - .025],
        top_points[top_points[:, 2] >= upper - .015],
    ]

    top_candidates = []

    for index, region in enumerate(regions):

        if len(region) < 100:
            continue

        try:
            coeff, _, _ = fit_plane(region)

            A = np.column_stack([
                top_points[:, :2],
                np.ones(len(top_points))
            ])

            keep = np.abs(
                A @ coeff - top_points[:, 2]
            ) < .003

            points = top_points[keep]

            if len(points) < 100:
                continue

            coeff = np.linalg.lstsq(
                A[keep], points[:, 2],
                rcond=None
            )[0]

            if np.linalg.norm(coeff[:2]) > .35:
                continue

            rmse = np.sqrt(np.mean(
                (A[keep] @ coeff - points[:, 2])**2
            ))

            if rmse > .003:
                continue

            rect = cv2.minAreaRect(
                points[:, :2].astype(np.float32)
            )

            dims = np.asarray(rect[1]) * 1000

            if not np.all((dims >= 30) & (dims <= 50)):
                continue

            top_candidates.append((
                len(points), coeff, points, rmse
            ))

            if index == 0:
                break

        except (AssertionError, ValueError,
                np.linalg.LinAlgError):
            continue

    assert top_candidates, "V7 NO VALID TOP SURFACE"

    _, top_plane, top_inliers, top_rmse = max(
        top_candidates,
        key=lambda c: c[0]
    )

    top = np.median(top_inliers, axis=0)
    top[2] = top_plane[0] * top[0] + top_plane[1] * top[1] + top_plane[2]
    radius = np.linalg.norm(world[:, :2] - top[:2], axis=1)
    support_points = world[(mask[v, u] == 0) & (radius > 0.035) & (radius < 0.13) & (world[:, 2] < top[2] - 0.025) & (world[:, 2] > top[2] - 0.15)]
    (plane, support_inliers, rmse) = fit_plane(support_points)
    (a, b, c) = plane
    normal = np.array([-a, -b, 1.0])
    normal /= np.linalg.norm(normal)
    height = (top[2] - a * top[0] - b * top[1] - c) / np.sqrt(1 + a * a + b * b)
    assert 0.025 < height < 0.12, 'INVALID OBJECT HEIGHT'
    center = top - normal * height / 2
    rect = cv2.minAreaRect(top_inliers[:, :2].astype(np.float32))
    size_mm = np.array(rect[1]) * 1000
    grasp = center.copy()
    direction = grasp[:2].copy()
    direction /= np.linalg.norm(direction)
    pregrasp = grasp.copy()
    pregrasp[:2] -= direction * 0.02
    result = {'object': 'blue block', 'frame_id': 'world', 'source_timestamp': target['timestamp'], 'top_center_m': top.tolist(), 'object_center_m': center.tolist(), 'object_height_m': float(height), 'observed_top_size_mm': size_mm.tolist(), 'support_plane': plane.tolist(), 'support_normal': normal.tolist(), 'support_rmse_mm': float(rmse * 1000), 'grasp_xyz_m': grasp.tolist(), 'pregrasp_xyz_m': pregrasp.tolist(), 'approach_distance_m': 0.02, 'object_width_mm': 40.0, 'frozen': True, 'execution_authorized': False}
    ex = np.array([1.,0.,0.])
    ex -= normal*np.dot(ex,normal)
    ex /= np.linalg.norm(ex)

    ey = np.cross(normal,ex)
    basis = np.column_stack([ex,ey,normal])

    local = (top_inliers-top) @ basis

    rect3d = cv2.minAreaRect(
        local[:,:2].astype(np.float32)
    )

    angle = np.deg2rad(rect3d[2])

    ox = np.cos(angle)*ex + np.sin(angle)*ey
    oy = np.cross(normal,ox)

    result["object_rotation"] = (
        np.column_stack([ox,oy,normal]).tolist()
    )

    result["support_rotation"] = basis.tolist()

    result["frozen"] = False
    result["top_rmse_mm"] = float(top_rmse*1000)
    return result



class LiveGeometry(Node):

    def __init__(self):

        super().__init__("live_grasp_geometry")

        self.bridge = CvBridge()
        self.frames = deque(maxlen=16)
        self.tracks = deque(maxlen=12)
        self.last_used = 0
        self.last_print = 0.
        self.count = 0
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
            [self.rgb,self.depth,self.info],
            queue_size=5,
            slop=.04
        )

        self.sync.registerCallback(self.receive)

        self.create_subscription(
            Detection2DArray,
            "/object_tracker/detections",
            self.tracks.append,
            qos
        )

        self.pub = self.create_publisher(
            String,
            "/dynamic_grasp/geometry",
            qos
        )

        self.surface_pub = self.create_publisher(
            Detection3DArray,
            "/dynamic_grasp/surface_track_test",
            qos
        )

        self.surface_sample = None

        self.create_timer(.10, self.update)

        print("LIVE GRASP GEOMETRY READY")
        print("CONTINUOUS RGB-D = ON")
        print("FROZEN SNAPSHOT = OFF")
        print("MOTION REQUESTS = 0")

    def stamp(self,msg):
        s = msg.header.stamp
        return s.sec*1000000000+s.nanosec

    def age(self,stamp):
        return (
            self.get_clock().now().nanoseconds-stamp
        )/1e9

    def receive(self,rgb,depth,info):

        self.frames.append((rgb,depth,info))

    def publish(self,result):

        msg = String()
        msg.data = json.dumps(result,allow_nan=False)
        self.pub.publish(msg)

    def associate(self,stamp,surface_reference):

        assert self.surface_sample is not None

        ident,ref,ts = self.surface_sample

        assert ts == stamp, "SOURCE STAMP MISMATCH"

        assert np.linalg.norm(
            np.asarray(ref)-surface_reference
        ) < 1e-8

        return ident,ref,ts

    def update(self):

        now = time.monotonic()

        if now-getattr(self,"last_debug",0.)>=1.:

            self.last_debug = now

            print(
                "LIVE INPUT:",
                "RGBD =",len(self.frames),
                "TRACKS =",len(self.tracks),
                "VALID OUTPUTS =",self.count,
                flush=True
            )

            if self.frames and self.tracks:

                ts = self.stamp(self.tracks[-1])

                differences = [
                    abs(self.stamp(f[0])-ts)/1e6
                    for f in self.frames
                ]

                print(
                    "SYNC MIN MS =",round(min(differences),1),
                    "TRACK AGE MS =",round(self.age(ts)*1000,1),
                    flush=True
                )


        if not self.frames or not self.tracks:

            self.publish({
                "valid":False,
                "reason":"WAITING RGBD OR TRACK"
            })

            return

        stamps = {
            self.stamp(m) for m in self.tracks
        }

        matched = [
            f for f in self.frames
            if self.stamp(f[0]) in stamps
        ]

        if not matched:
            self.publish({
                "valid":False,
                "reason":"NO EXACT TRACK FRAME"
            })
            return

        rgb,depth,info = max(
            matched,
            key=lambda f:self.stamp(f[0])
        )

        stamp = min(
            self.stamp(rgb),
            self.stamp(depth)
        )

        if stamp <= self.last_used:
            return

        self.last_used = stamp

        start = time.monotonic()

        try:

            assert -.05<=self.age(stamp)<=.35, (
                "STALE RGB FRAME"
            )

            assert -.05<=self.age(
                self.stamp(depth)
            )<=.35, "STALE DEPTH FRAME"

            data,reference = self.locate(
                rgb,depth,info
            )

            result = build_geometry(
                data,
                {
                    "world_xyz_m": reference.tolist(),
                    "timestamp": stamp/1e9
                }
            )

            dims = np.array(
                result["observed_top_size_mm"]
            )

            assert np.all(
                (dims>=30)&(dims<=50)
            ), "OBJECT SIZE MISMATCH"

            assert result["support_rmse_mm"]<=3.
            assert result["top_rmse_mm"]<=3.

            ident, track_ref, track_stamp = self.associate(
                stamp,
                np.asarray(reference)
            )

            assert -.05<=self.age(stamp)<=.35, (
                "GEOMETRY TOO OLD"
            )

            result.update({
                "valid": True,
                "track_id": ident,
                "track_reference_m": track_ref,
                "surface_reference_m": reference.tolist(),
                "association_method": "EXACT_FRAME_BBOX_COMPONENT",
                "track_stamp_ns": track_stamp,
                "source_stamp_ns": stamp,
                "processing_ms":
                    (time.monotonic()-start)*1000
            })

            self.publish(result)

            self.count += 1

            if time.monotonic()-self.last_print>=1.:

                self.last_print = time.monotonic()

                print(
                    "LIVE TARGET",
                    "ID =",ident,
                    "COUNT =",self.count,
                    "PREGRASP MM =",
                    np.round(
                        np.array(
                            result["pregrasp_xyz_m"]
                        )*1000,2
                    ),
                    "GRASP MM =",
                    np.round(
                        np.array(
                            result["grasp_xyz_m"]
                        )*1000,2
                    ),
                    "AGE MS =",
                    round(self.age(stamp)*1000,1),
                    "PROCESS MS =",
                    round(result["processing_ms"],1),
                    flush=True
                )

        except Exception as e:

            self.publish({
                "valid":False,
                "source_stamp_ns":stamp,
                "reason":str(e)
            })

            if str(e)!=self.last_error:
                self.last_error = str(e)
                print("GEOMETRY HOLD:",e)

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

        # Associate RGB-D components with the live tracked object.
        stamp = self.stamp(rgb_msg)

        assert self.tracks, "NO TRACK DATA"

        tracked = min(
            self.tracks,
            key=lambda m: abs(self.stamp(m)-stamp)
        )

        assert abs(
            self.stamp(tracked)-stamp
        ) <= 150000000, "TRACK TIME MISMATCH"

        assert -.05 <= self.age(
            self.stamp(tracked)
        ) <= .35, "STALE TRACK"

        assert tracked.header.frame_id == frame

        assert self.stamp(tracked)==stamp, (
            "TRACK FRAME MISMATCH"
        )

        objects = [
            d for d in tracked.detections
            if d.id and d.results
            and d.results[0].hypothesis.class_id=="blue block"
            and d.results[0].hypothesis.score>=.28
        ]

        assert len(objects)==1, "NO UNIQUE BLUE TRACK"

        det = objects[0]
        bbox = det.bbox

        cx = float(bbox.center.position.x)
        cy = float(bbox.center.position.y)
        w = float(bbox.size_x)
        h = float(bbox.size_y)

        assert np.all(np.isfinite([cx,cy,w,h]))
        assert w>1 and h>1

        x1 = max(0,int(np.floor(cx-w/2)))
        x2 = min(depth.shape[1],int(np.ceil(cx+w/2)))
        y1 = max(0,int(np.floor(cy-h/2)))
        y2 = min(depth.shape[0],int(np.ceil(cy+h/2)))

        assert x2>x1 and y2>y1

        box_area = (x2-x1)*(y2-y1)
        candidates = []

        for i in range(1,n):

            area = int(stats[i,cv2.CC_STAT_AREA])

            if area<300:
                continue

            intersection = np.count_nonzero(
                labels[y1:y2,x1:x2]==i
            )

            coverage = intersection/area
            fill = intersection/box_area

            if coverage>=.85 and fill>=.40:
                candidates.append(i)

        assert len(candidates)==1, (
            "AMBIGUOUS RGB INSTANCE"
        )

        best = candidates[0]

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

        assert np.all(np.isfinite(world_xyz))

        source = min(
            (rgb_msg,depth_msg),
            key=self.stamp
        )

        source_stamp = self.stamp(source)

        assert -.05<=self.age(source_stamp)<=.35

        output = Detection3DArray()
        output.header = source.header

        d3 = Detection3D()
        d3.header = output.header
        d3.id = det.id

        result = ObjectHypothesisWithPose()
        result.hypothesis = det.results[0].hypothesis

        p = result.pose.pose.position
        p.x,p.y,p.z = map(float,camera_xyz)

        result.pose.pose.orientation.w = 1.0

        d3.results.append(result)
        d3.bbox.center = result.pose.pose

        output.detections.append(d3)

        self.surface_sample = (
            det.id,
            world_xyz.tolist(),
            source_stamp
        )

        self.surface_pub.publish(output)


        return {
            "depth": depth,
            "mask": component,
            "K": K,
            "D": D,
            "R": R,
            "T": T
        }, world_xyz




def main():

    rclpy.init()
    node = LiveGeometry()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
