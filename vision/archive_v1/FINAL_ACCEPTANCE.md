# V1 Final Acceptance — 2026-11-27

## Baseline
- Commit: 4482430af799c5be33ad814e77f62d0700bbf34a
- Tag: real-vision-tracking-v0.1
- Project: openmanipulator-x-vision-v1
- Runtime ROS Domain: 189

## Architecture
RealSense -> YOLO11s -> Tracker -> SAM2 -> Mask3D
-> calibrated TF -> Final Tracker -> local senior IK
-> FollowJointTrajectory -> Dynamixel

## Tracking parameters
- Control: 10 Hz
- Horizon: 0.14 s
- Cartesian step: 35 mm
- Joint step: 0.100 rad
- Fixed Z and pitch
- Grasp disabled

## Verified results
- Hardware packages: 4/4 PASS
- Vision packages: 17/17 PASS
- Offline build and imports: PASS
- Detector startup: PASS
- Tracker startup: PASS
- SAM2 CUDA startup: PASS
- Mask3D startup: PASS
- Calibrated TF with mock internal TF: PASS
- Final with rejecting mock action server: PASS
- Motion requests during offline Final test: 0
- Local IK import: PASS
- Original Final source integrity: PASS

## Evidence
- archive_v1/reproduction_20261127_101917/
- v1_runtime/offline_20261127_102338/
- v1_runtime/offline_final_20261127_102525/
- archive_v1/senior_ik.sha256

## Limitations
- Physical tracking has not been retested.
- Offline nodes were tested in separate sessions.
- Real image inference has not been retested.
- Historical external dependency hashes remain unverified.
- ROS, CUDA and system Python remain shared.
- Existing SciPy/NumPy compatibility warning retained.
- New physical startup wrapper requires live validation.

## Runtime
Use v1_runtime/start.sh.
Do not directly run historical hard-coded startup scripts.
