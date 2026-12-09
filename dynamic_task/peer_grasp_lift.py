import os
import sys
import json
import time
import copy
import fcntl
import argparse
import importlib.util
import numpy as np

from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
PEER = ROOT/"peer"

HANDOFF = ROOT/"plans"/"dynamic_grasp_handoff.json"


def require(ok,message):

    if not ok:
        raise RuntimeError(message)


def close_if_ready(node,tracker,arm_idle):

    # Called only by the unified real controller.
    # Never send a gripper command during arm motion.

    require(
        os.environ.get(
            "PEER_GRASP_EXECUTE","0"
        )=="1",
        "GRIPPER EXECUTION NOT AUTHORIZED"
    )

    require(
        arm_idle,
        "ARM ACTION STILL ACTIVE"
    )

    if tracker.stage!="APPROACH":

        node.ready_since = None
        return False

    if abs(tracker.height_offset)>1e-9:

        raise RuntimeError(
            "NONZERO GRASP OFFSET NEEDS "
            "CONSISTENT CAPTURE GEOMETRY"
        )

    require(
        not HANDOFF.exists(),
        "PREVIOUS PAYLOAD RECORD EXISTS"
    )

    if not node.fresh():

        node.ready_since = None
        return False

    g = copy.deepcopy(node.geometry)
    live = node.live_target()

    if g is None or not node.same_target(g,live):

        node.ready_since = None
        return False

    tcp = node.reference.arm.fk(
        node.q
    )[:3,3]

    error = np.linalg.norm(
        tcp-np.asarray(g["grasp_xyz_m"])
    )

    if error>.003:

        node.ready_since = None
        return False

    if node.ready_since is None:

        node.ready_since = time.monotonic()
        return False

    if not node.stable():
        return False

    q0 = node.q.copy()

    print(
        "CAPTURE ALIGNMENT MM =",
        error*1000
    )

    print("PEER AUTO CLOSE START")

    # Existing V5 implementation includes:
    # finger collision checks, action result,
    # gripper gap, motor error and arm feedback.

    if not node.auto_close(g):
        return False

    raw = node.read(
        15,"Present Position"
    )

    actual = np.asarray([
        node.read(id,"Present Position")
        for id in range(11,15)
    ],dtype=float)

    actual = (
        actual-2048
    )*2*np.pi/4096

    require(
        np.max(np.abs(actual-q0))<=.01,
        "ARM MOVED AFTER CAPTURE"
    )

    data = {
        "source":"Dynamic Peer",
        "capture_verified":True,
        "lift_authorized":False,
        "created_ns":time.time_ns(),
        "track_id":g["track_id"],
        "geometry":copy.deepcopy(g),
        "grasp_q":actual.tolist(),
        "gripper_raw":int(raw),
        "grasp_xyz_m":g["grasp_xyz_m"],
        "height_offset_mm":0
    }

    HANDOFF.parent.mkdir(
        parents=True,exist_ok=True
    )

    with HANDOFF.open("x") as f:

        json.dump(
            data,f,
            indent=2,
            allow_nan=False
        )

    print("DYNAMIC CAPTURE = PASS")
    print("GRASP HANDOFF =",HANDOFF)
    print("PAYLOAD PHYSICAL CHECK REQUIRED")
    print("AUTO LIFT = NOT STARTED")

    return True


def load_peer_executor():

    path = PEER/"auto_fixed_grasp.py"

    require(
        path.is_file(),
        "PEER EXECUTOR MISSING"
    )

    sys.path.insert(0,str(PEER))

    spec = importlib.util.spec_from_file_location(
        "dynamic_peer_lift_executor",
        path
    )

    module = importlib.util.module_from_spec(spec)

    spec.loader.exec_module(module)

    require(
        module.ROOT.resolve()==PEER.resolve(),
        "PEER ROOT MISMATCH"
    )

    return module


def verify_payload_feedback(record,peer):

    import rclpy

    from rclpy.node import Node
    from dynamixel_interfaces.srv import GetDataFromDxl

    rclpy.init()

    node = Node("dynamic_payload_preflight")

    try:

        client = node.create_client(
            GetDataFromDxl,
            "/dynamixel_hardware_interface/get_dxl_data"
        )

        require(
            client.wait_for_service(timeout_sec=3.),
            "DYNAMIXEL SERVICE UNAVAILABLE"
        )

        def read(id,item):

            req = GetDataFromDxl.Request()
            req.id = id
            req.item_name = item
            req.timeout_sec = .2

            future = client.call_async(req)

            rclpy.spin_until_future_complete(
                node,future,timeout_sec=1.
            )

            require(
                future.done(),
                "HARDWARE READ TIMEOUT"
            )

            response = future.result()

            require(
                response.result,
                "HARDWARE READ FAILED"
            )

            return response.item_data

        raw = []

        for id in range(11,16):

            require(
                read(id,"Torque Enable")==1,
                "TORQUE OFF"
            )

            require(
                read(id,"Hardware Error Status")==0,
                "MOTOR ERROR"
            )

            raw.append(
                read(id,"Present Position")
            )

        q = (
            np.asarray(raw[:4])-2048
        )*2*np.pi/4096

        require(
            np.max(np.abs(
                q-np.asarray(record["grasp_q"])
            ))<=.003,
            "ARM POSITION CHANGED AFTER GRASP"
        )

        require(
            abs(raw[4]-record["gripper_raw"])
            <=peer.HOLD_TOL,
            "GRIPPER POSITION CHANGED"
        )

        require(
            read(15,"Operating Mode")==5,
            "GRIPPER MODE MISMATCH"
        )

        require(
            read(15,"Drive Mode") & 4 == 0,
            "GRIPPER DRIVE MODE MISMATCH"
        )

        require(
            read(15,"Current Limit")
            >=peer.GOAL_CURRENT,
            "CURRENT LIMIT MISMATCH"
        )

        for item,value in (
            ("Goal Current",peer.GOAL_CURRENT),
            ("Profile Velocity",peer.PROFILE_V),
            ("Profile Acceleration",peer.PROFILE_A)
        ):

            require(
                read(15,item)==value,
                "GRIPPER PROFILE MISMATCH"
            )

        print("PAYLOAD FEEDBACK = PASS")

    finally:

        node.destroy_node()
        rclpy.try_shutdown()


def lift():

    require(
        ROOT.name=="openmanipulator-x-dynamic-grasp-v1",
        "WRONG PROJECT"
    )

    require(
        os.environ.get("ROS_DOMAIN_ID")=="201",
        "WRONG ROS DOMAIN"
    )

    require(
        os.environ.get("PEER_LIFT_EXECUTE","0")=="1",
        "LIFT NOT AUTHORIZED"
    )

    with open(PEER/".auto_task.lock","a") as lock:

        fcntl.flock(
            lock.fileno(),
            fcntl.LOCK_EX|fcntl.LOCK_NB
        )

        record = json.loads(
            HANDOFF.read_text()
        )

        require(
            record["capture_verified"] is True,
            "CAPTURE NOT VERIFIED"
        )

        peer = load_peer_executor()

        verify_payload_feedback(record,peer)

        require(
            input(
                "Confirm secure physical grip and "
                "clear lift path. Type CARRY: "
            ).strip()=="CARRY",
            "PAYLOAD NOT CONFIRMED"
        )

        # Check actual payload feedback again after operator confirmation.
        verify_payload_feedback(record,peer)

        geometry = record["geometry"]

        timestamp = (
            geometry["source_stamp_ns"]/1e9
        )

        original_load = peer.load

        def dynamic_load(name):

            if name=="targets/grasp_target.json":

                g = copy.deepcopy(geometry)
                g["source_timestamp"] = timestamp

                return g

            if name=="plans/auto_grasp_plan.json":

                return {
                    "target_timestamp":timestamp,
                    "grasp_xyz_m":
                        record["grasp_xyz_m"],
                    "height_offset_mm":
                        record["height_offset_mm"]
                }

            return original_load(name)

        peer.load = dynamic_load

        args = SimpleNamespace(
            check=False,
            gripper_test=False,
            release=False,
            resume=False,
            resume_transit=False,
            resume_return=False,
            home_only=False,
            lift_only=True
        )

        archive = HANDOFF.with_name(
            "dynamic_grasp_lift_started_"
            +str(time.time_ns())+".json"
        )

        # Preserve the capture record but prevent
        # an automatic retry after partial movement.

        HANDOFF.rename(archive)

        print("PEER ORIGINAL LIFT = LOADED")
        print("LIFT HEIGHT = 50 MM")
        print("HOME RETURN = OFF")

        try:

            peer.task(args)

            print("DYNAMIC PEER LIFT = PASS")

        finally:

            peer.load = original_load

            print(
                "CAPTURE RECORD ARCHIVED =",
                archive
            )

            print("NO AUTOMATIC RETRY")


if __name__=="__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--lift",
        action="store_true"
    )

    args = parser.parse_args()

    if args.lift:

        lift()

    else:

        print("PEER GRASP LIFT MODULE READY")
        print("MOTION REQUESTS = 0")
