import copy
import json
from rosidl_runtime_py.convert import message_to_ordereddict
import time
import fcntl
import threading
import numpy as np
import rclpy

from collections import deque
from concurrent.futures import ThreadPoolExecutor

from rclpy.node import Node
from rclpy.executors import SingleThreadedExecutor

from moveit_msgs.msg import PlanningSceneComponents
from moveit_msgs.srv import GetPlanningScene

from dynamic_task import peer_planner_core as core

from dynamic_task.dynamic_grasp_v5_fast_test import (
    DynamicGrasp, ROOT, check_start
)

STOP = threading.Event()


def planner_worker(g, q0):

    worker = Node("dynamic_peer_planner_worker")

    executor = SingleThreadedExecutor()
    executor.add_node(worker)

    clients = {}

    def call(service, name, request):

        if STOP.is_set():
            raise RuntimeError("PLANNING STOPPED")

        if name not in clients:
            clients[name] = worker.create_client(
                service, name
            )

        client = clients[name]

        assert client.wait_for_service(
            timeout_sec=3.
        ), name

        future = client.call_async(request)
        deadline = time.monotonic()+15.

        while not future.done():

            if STOP.is_set():
                future.cancel()
                raise RuntimeError("PLANNING STOPPED")

            if time.monotonic() >= deadline:
                future.cancel()
                raise RuntimeError("TIMEOUT: "+name)

            executor.spin_once(timeout_sec=.01)

        return future.result()

    core.call = call

    begin = time.monotonic()

    try:

        req = GetPlanningScene.Request()

        req.components.components = (
            PlanningSceneComponents.ROBOT_STATE
        )

        start = call(
            GetPlanningScene,
            "/get_planning_scene",
            req
        ).scene.robot_state

        assert np.max(
            np.abs(core.arm_values(start)-q0)
        ) < .008, "START STATE CHANGED"

        assert core.valid(start), "INVALID START"

        for offset in (0, 10, 15):

            grasp = np.array(g["grasp_xyz_m"])
            pre = np.array(g["pregrasp_xyz_m"])

            grasp[2] += offset/1000
            pre[2] += offset/1000

            print(
                "PEER HEIGHT OFFSET MM =",offset,
                flush=True
            )

            for seed in core.ik_seeds(grasp):

                goal = core.solve_ik(
                    grasp, start, seed
                )

                if goal is None:
                    continue

                pre_goal = core.solve_ik(
                    pre, start,
                    core.arm_values(goal)
                )

                if pre_goal is None:
                    continue

                print("PEER IK = PASS",flush=True)

                transit = core.plan_transit(
                    start, pre_goal
                )

                if transit is None:
                    continue

                print(
                    "PEER TRANSIT = PASS",
                    flush=True
                )

                approach_start = core.final_state(
                    start, transit
                )

                approach = core.plan_approach(
                    approach_start, goal
                )

                if approach is None:
                    continue

                print(
                    "PEER APPROACH = PASS",
                    flush=True
                )

                print(
                    "GLOBAL PLAN TIME SEC =",
                    round(time.monotonic()-begin,3),
                    flush=True
                )

                transit_checked = (
                    core.prepare_execution(
                        transit,start,"TRANSIT"
                    )
                )

                if transit_checked is None:
                    continue

                approach_checked = (
                    core.prepare_execution(
                        approach,
                        approach_start,
                        "APPROACH"
                    )
                )

                if approach_checked is None:
                    continue

                return {
                    "offset":offset,
                    "transit":message_to_ordereddict(
                        transit_checked
                    ),
                    "approach":message_to_ordereddict(
                        approach_checked
                    ),
                    "pre_q":core.arm_values(
                        approach_start
                    ),
                    "grasp_q":core.arm_values(
                        core.final_state(
                            approach_start,approach
                        )
                    ),
                    "seconds":time.monotonic()-begin
                }

        return None

    finally:
        executor.remove_node(worker)
        executor.shutdown()
        worker.destroy_node()


def main():

    lock = open(ROOT/"peer/.auto_task.lock","a")

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX|fcntl.LOCK_NB
    )

    rclpy.init()

    node = DynamicGrasp()

    pool = ThreadPoolExecutor(max_workers=1)

    window = deque(maxlen=5)
    last_stamp = 0

    def collect():

        nonlocal last_stamp

        rclpy.spin_once(node,timeout_sec=.01)

        if node.loss_pending:
            node.acknowledge_hold()
            window.clear()

        if not node.fresh():
            return

        stamp = node.geometry_stamp

        if stamp <= last_stamp:
            return

        if window and (
            stamp-last_stamp > 350000000
            or window[-1]["track_id"]
            != node.geometry["track_id"]
        ):
            window.clear()

        last_stamp = stamp

        window.append(
            copy.deepcopy(node.geometry)
        )

    def median_xyz():

        return np.median(
            [x["grasp_xyz_m"] for x in window],
            axis=0
        )

    try:

        print("===== DYNAMIC PEER V1 =====")
        print("ASYNC PLANNING = ON")
        print("ARM MOTION = DISABLED")
        print("GRIPPER MOTION = DISABLED")

        check_start(node)

        deadline = time.monotonic()+15.
        g = None

        while time.monotonic()<deadline:

            collect()

            if len(window)<5:
                continue

            if not node.fresh():
                continue

            candidate = copy.deepcopy(window[-1])

            delta = np.linalg.norm(
                np.asarray(candidate["grasp_xyz_m"])
                -median_xyz()
            )

            if delta>.004:
                continue

            if not node.update_scene(candidate):
                continue

            g = candidate
            break

        assert g is not None, "NO STABLE TARGET"

        q0 = node.q.copy()
        reference = median_xyz().copy()
        epoch = node.epoch

        print("PLAN TARGET ID =",g["track_id"])
        print("PLAN TARGET MM =",
              np.asarray(g["grasp_xyz_m"])*1000)
        print("PLAN MEDIAN MM =",reference*1000)

        future = pool.submit(
            planner_worker,g,q0
        )

        start = time.monotonic()
        last_print = start
        initial_count = node.geometry_count

        while not future.done():

            collect()

            now = time.monotonic()

            if now-last_print>=1.:

                last_print = now

                displacement = (
                    np.linalg.norm(
                        median_xyz()-reference
                    )*1000
                    if window else float("nan")
                )

                print(
                    "ASYNC PLANNING:",
                    "TIME SEC =",round(now-start,2),
                    "GEOMETRY RX =",
                    node.geometry_count-initial_count,
                    "TARGET DRIFT MM =",
                    round(displacement,2),
                    "FRESH =",node.fresh(),
                    flush=True
                )

        result = future.result()

        # Obtain fresh observations after planning.
        final_deadline = time.monotonic()+2.
        previous_stamp = last_stamp

        while time.monotonic()<final_deadline:

            collect()

            if (
                last_stamp>previous_stamp
                and len(window)==5
                and node.fresh()
            ):
                break

        fresh = (
            len(window)==5
            and last_stamp>previous_stamp
            and node.fresh()
        )

        drift = (
            np.linalg.norm(
                median_xyz()-reference
            )*1000
            if fresh else float("inf")
        )

        same_id = (
            fresh
            and node.target_id==g["track_id"]
            and node.epoch==epoch
        )

        shape_ok = (
            fresh and node.same_target(
                window[-1],g,limit=.008
            )
        )

        arm_ok = (
            node.q is not None
            and np.max(np.abs(node.q-q0))<.003
        )

        print("\n===== ASYNC PEER RESULT =====")
        print("PEER PLAN =",
              "PASS" if result else "FAIL")
        print("GEOMETRY UPDATES DURING PLAN =",
              node.geometry_count-initial_count)
        print("FINAL FRESH =",fresh)
        print("SAME TARGET ID =",same_id)
        print("MEDIAN DRIFT MM =",drift)
        print("GEOMETRY CONSISTENT =",shape_ok)
        print("ARM UNCHANGED =",arm_ok)

        accepted = (
            result is not None
            and fresh
            and same_id
            and shape_ok
            and arm_ok
            and drift<=8.
        )

        print(
            "ASYNC SNAPSHOT PLAN =",
            "PASS" if accepted else "REJECT"
        )

        if accepted:

            out = ROOT/"plans"/"dynamic_peer_candidate.json"
            out.parent.mkdir(parents=True,exist_ok=True)

            data = {
                "source":"Dynamic Peer Async V1",
                "execution_authorized":False,
                "track_id":g["track_id"],
                "source_stamp_ns":g["source_stamp_ns"],
                "geometry":g,
                "start_q":q0.tolist(),
                "pregrasp_q":result["pre_q"].tolist(),
                "grasp_q":result["grasp_q"].tolist(),
                "height_offset_mm":result["offset"],
                "planning_seconds":result["seconds"],
                "transit":result["transit"],
                "approach":result["approach"],
                "median_drift_mm":float(drift),
                "dense_collision_check":True
            }

            temporary=out.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(data,indent=2,allow_nan=False))
            temporary.replace(out)

            print("CANDIDATE PLAN SAVED =",out)

            for key in ("transit","approach"):

                points = data[key]["joint_trajectory"]["points"]

                q = np.asarray([
                    p["positions"] for p in points
                ])

                print(key.upper(),"POINTS =",len(q))
                print(key.upper(),"MIN Q =",q.min(axis=0))
                print(key.upper(),"MAX Q =",q.max(axis=0))

        if result:
            print("TOTAL PLANNING SEC =",
                  round(result["seconds"],3))
            print("PREGRASP Q =",result["pre_q"])
            print("GRASP Q =",result["grasp_q"])

        if not accepted:
            raise RuntimeError("NO ACCEPTED FRESH CANDIDATE")

    finally:

        STOP.set()
        pool.shutdown(wait=True)

        print("EXECUTION AUTHORIZED = NO")
        print("MOTION REQUESTS = 0")

        node.destroy_node()
        rclpy.try_shutdown()
        lock.close()


if __name__=="__main__":
    main()
