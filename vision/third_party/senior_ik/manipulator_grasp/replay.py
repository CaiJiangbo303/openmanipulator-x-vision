"""Offline image replay: uses no ROS graph and never creates action clients."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from .geometry import from_pose, load_config, pose_dict
from .perception import CubeEstimator, model_digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--camera-info', required=True, type=Path)
    parser.add_argument('--handeye-profile', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a new file to preserve earlier records')
    c = load_config(args.config)
    info = yaml.safe_load(args.camera_info.read_text())
    profile = yaml.safe_load(args.handeye_profile.read_text())
    result = {'schema_version': 1, 'source': 'offline_replay', 'valid': False,
              'image': str(args.image.resolve()), 'image_sha256': hashlib.sha256(args.image.read_bytes()).hexdigest(),
              'model_digest': model_digest(c), 'frame_id': c['world_frame']}
    try:
        if info['header']['frame_id'] != c['optical_frame'] or info['distortion_model'] not in ('plumb_bob', 'rational_polynomial'):
            raise ValueError('CameraInfo frame/model mismatch')
        if profile['parent_frame'] != c['world_frame'] or profile['optical_frame'] != c['optical_frame'] or profile['transform_semantics'] != 'parent_to_optical':
            raise ValueError('Extrinsic profile frame/semantics mismatch')
        image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (info['height'], info['width']):
            raise ValueError('Image resolution does not match CameraInfo')
        camera_cube, quality = CubeEstimator(c).detect(image, np.array(info['k']).reshape(3, 3), info['d'])
        t = profile['transform']
        world_camera = from_pose({'position_m': [t['translation'][k] for k in 'xyz'],
                                  'quaternion_xyzw': [t['rotation'][k] for k in ['x', 'y', 'z', 'w']]})
        result.update(valid=True, pose=pose_dict(world_camera @ camera_cube), camera_cube=pose_dict(camera_cube),
                      quality=quality, reason='single_image_only_not_temporal_or_absolute_accuracy_validation')
    except (ValueError, cv2.error) as exc:
        result['reason'] = str(exc)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'valid': result['valid'], 'output': str(args.output.resolve()), 'reason': result['reason']}, ensure_ascii=False))
    return 0 if result['valid'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
