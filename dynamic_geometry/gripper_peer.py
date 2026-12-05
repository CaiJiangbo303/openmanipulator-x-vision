"""Peer 2026-11-29 calibration: 0mm at 1425, 60mm at 2928."""
RAW_MIN=1425
RAW_MAX=2928
OPEN_RAW=2677
OPEN_JOINT=.004
CLOSE_JOINT=-.010
CLOSE_RAW=1976
GOAL_CURRENT=50
PROFILE_V=10
PROFILE_A=5
OPEN_TOL=50  # 1mm per finger, matching controller goal_tolerance
HOLD_TOL=8   # V1 held-position monitoring retained

def joint_from_raw(raw):
    if not RAW_MIN-4 <= raw <= RAW_MAX+4:
        raise RuntimeError(f"Gripper outside calibrated range: {raw}")
    return -.021+.03*(raw-RAW_MIN)/(RAW_MAX-RAW_MIN)

def width_mm(raw):
    return 1000*(.042+2*joint_from_raw(raw))
