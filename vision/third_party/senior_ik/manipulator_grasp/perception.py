"""Multi-face cube PnP, explicit single-face ambiguity and stability gates."""
import hashlib
import json

import cv2
import numpy as np

from .geometry import Cube, finite, inverse, points, pose_error, transform


def model_digest(config):
    return hashlib.sha256(json.dumps(config['cube'], sort_keys=True).encode()).hexdigest()


class CubeEstimator:
    def __init__(self, config):
        self.config = config
        self.cube = Cube(config['cube'])
        self.policy = config['perception']
        self.dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config['cube']['dictionary']))
        self.parameters = cv2.aruco.DetectorParameters_create() if hasattr(cv2.aruco, 'DetectorParameters_create') else cv2.aruco.DetectorParameters()
        self.parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self.detector = cv2.aruco.ArucoDetector(self.dictionary, self.parameters) if hasattr(cv2.aruco, 'ArucoDetector') else None

    def detect(self, image, k, distortion):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        detected = self.detector.detectMarkers(gray) if self.detector else cv2.aruco.detectMarkers(gray, self.dictionary, parameters=self.parameters)
        corners, ids, _ = detected
        if ids is None:
            raise ValueError('No target markers detected')
        target_ids = [int(v) for v in ids.ravel() if int(v) in self.cube.faces]
        if len(set(target_ids)) != len(target_ids):
            raise ValueError('Duplicate target marker ID in one image')
        return self.estimate({int(mid): finite(c, (1, 4, 2)).reshape(4, 2) for mid, c in zip(ids.ravel(), corners)}, k, distortion)

    def estimate(self, detections, k, distortion):
        k = finite(k, (3, 3))
        distortion = finite(distortion).reshape(-1)
        usable = {}
        for mid, corner in detections.items():
            if mid not in self.cube.faces:
                continue
            c = finite(corner, (4, 2))
            short = np.linalg.norm(c - np.roll(c, -1, axis=0), axis=1).min()
            if short >= self.policy['min_edge_px']:
                usable[mid] = c
        if not usable:
            raise ValueError('No complete target face with sufficient pixel size')
        ids = sorted(usable)
        if len(ids) == 1:
            mid = ids[0]
            s = self.cube.marker / 2
            square = np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float64)
            _, rs, ts, _ = cv2.solvePnPGeneric(square, usable[mid], k, distortion, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            hypotheses = []
            for r, t in zip(rs, ts):
                candidate = transform(cv2.Rodrigues(r)[0], t.reshape(3)) @ inverse(self.cube.faces[mid]['transform'])
                if self._faces_forward(candidate, ids):
                    error = self._error(candidate, usable, k, distortion)
                    hypotheses.append((error, candidate))
            hypotheses.sort(key=lambda h: h[0])
            if not hypotheses:
                raise ValueError('No front-facing positive-depth solution')
            if len(hypotheses) > 1 and hypotheses[1][0] - hypotheses[0][0] < self.policy['ambiguity_gap_px']:
                raise ValueError('Single-face planar pose is ambiguous')
            error, pose = hypotheses[0]
        else:
            obj = np.concatenate([self.cube.faces[mid]['corners'] for mid in ids]).astype(np.float64)
            img = np.concatenate([usable[mid] for mid in ids])
            ok, r, t, inliers = cv2.solvePnPRansac(obj, img, k, distortion, iterationsCount=150,
                                                reprojectionError=self.policy['max_reprojection_px']*2,
                                                confidence=.999, flags=cv2.SOLVEPNP_EPNP)
            # Reject mixed/partial face fits rather than silently invent a face.
            if not ok or inliers is None or len(inliers) != len(obj):
                raise ValueError('Multi-face fit lacks consensus across all corners')
            ok, r, t = cv2.solvePnP(obj, img, k, distortion, r, t, True, flags=cv2.SOLVEPNP_ITERATIVE)
            if not ok:
                raise ValueError('Multi-face refinement failed')
            pose = transform(cv2.Rodrigues(r)[0], t.reshape(3))
            if not self._faces_forward(pose, ids):
                raise ValueError('Invalid multi-face geometry')
            error = self._error(pose, usable, k, distortion)
        if error > self.policy['max_reprojection_px']:
            raise ValueError('Reprojection error exceeds threshold')
        return pose, {'visible_ids': ids, 'reprojection_px': error,
                      'corners_px': {str(mid): usable[mid].tolist() for mid in ids},
                      'mode': 'noncoplanar' if len(ids) > 1 else 'single_face_unambiguous'}

    def _faces_forward(self, pose, ids):
        for mid in ids:
            face = self.cube.faces[mid]
            corners = points(pose, face['corners'])
            if corners[:, 2].min() <= .01:
                return False
            f = pose @ face['transform']
            toward_camera = -f[:3, 3] / np.linalg.norm(f[:3, 3])
            if f[:3, 2] @ toward_camera < self.policy['min_face_cosine']:
                return False
        return True

    def _error(self, pose, usable, k, distortion):
        r = cv2.Rodrigues(pose[:3, :3])[0]
        errors = []
        for mid, img in usable.items():
            projected, _ = cv2.projectPoints(self.cube.faces[mid]['corners'], r, pose[:3, 3], k, distortion)
            errors.extend(np.linalg.norm(projected.reshape(4, 2)-img, axis=1))
        # Maximum corner residual is a stricter gate than global RMS.
        return float(max(errors))


class Stability:
    def __init__(self, policy):
        self.policy, self.previous, self.stamp_ns, self.count = policy, None, 0, 0

    def reset(self):
        self.previous, self.count = None, 0

    def update(self, pose, stamp_ns):
        if stamp_ns <= self.stamp_ns:
            self.reset()
            return False
        contiguous = (stamp_ns-self.stamp_ns)*1e-9 <= self.policy['max_age_s']
        p, angle = pose_error(self.previous, pose) if self.previous is not None else (np.inf, np.inf)
        self.count = self.count+1 if contiguous and p <= self.policy['max_frame_translation_m'] and angle <= np.deg2rad(self.policy['max_frame_rotation_deg']) else 1
        self.previous, self.stamp_ns = pose.copy(), stamp_ns
        return self.count >= self.policy['stable_frames']
