import os
import sys
import json
import time
import fcntl
import argparse
import subprocess
import signal

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PLAN = ROOT/"plans/dynamic_peer_candidate.json"

HANDOFF = ROOT/"plans/dynamic_grasp_handoff.json"

REMAP = [
    "--ros-args",
    "-r",
    "/object_localizer/detections_3d_mask:=/dynamic_grasp/surface_track_test",
    "-r",
    "/dynamic_grasp/geometry:=/dynamic_grasp/geometry_surface_test"
]


def require(ok,message):

    if not ok:
        raise RuntimeError(message)


def static_check():

    files = [
        "dynamic_task/live_geometry_surface_v2.py",
        "dynamic_task/dynamic_grasp_v5_fast_test.py",
        "dynamic_task/peer_planner_core.py",
        "dynamic_task/peer_async_v1.py",
        "dynamic_task/peer_async_plan_export.py",
        "dynamic_task/peer_transit_real.py",
        "dynamic_task/peer_local_tracking.py",
        "dynamic_task/peer_grasp_lift.py",
        "dynamic_task/dynamic_peer_final.py",
        "peer/auto_fixed_grasp.py"
    ]

    for name in files:

        path = ROOT/name

        require(path.is_file(),"MISSING: "+name)

        compile(
            path.read_text(),
            str(path),
            "exec"
        )

        print("SYNTAX PASS:",name)

    print("\nDYNAMIC PEER FINAL STATIC CHECK = PASS")
    print("ROS NODES STARTED = 0")
    print("MOTION REQUESTS = 0")


def run_stage(module,markers,env_extra=None,args=None):

    env = os.environ.copy()

    env["GRASP_EXECUTE"] = "0"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    if env_extra:
        env.update(env_extra)

    command = [
        sys.executable,
        "-u",
        "-m",
        module
    ]+list(args or [])

    print("\nSTART STAGE:",module,flush=True)

    child = subprocess.Popen(
        command,
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT
    )

    output = bytearray()

    try:

        while True:

            chunk = os.read(
                child.stdout.fileno(),
                4096
            )

            if not chunk:
                break

            output.extend(chunk)

            sys.stdout.buffer.write(chunk)
            sys.stdout.buffer.flush()

        code = child.wait()

    except KeyboardInterrupt:

        print(
            "STOP REQUESTED. "
            "Waiting for child action cleanup.",
            flush=True
        )

        # Ctrl+C at the terminal normally reaches both processes.
        # If cleanup does not finish, do not advance or claim a stop.
        try:
            child.wait(timeout=8.)
        except subprocess.TimeoutExpired:
            print("CHILD STOP NOT VERIFIED; USE PHYSICAL SAFETY STOP",flush=True)
            child.send_signal(signal.SIGINT)
            raise RuntimeError("CHILD STILL RUNNING: VERIFY PHYSICAL STOP")
        raise

    finally:

        child.stdout.close()

    require(
        code==0,
        "STAGE PROCESS FAILED: "+module
    )

    text = output.decode(errors="replace")

    for marker in markers:

        require(
            marker in text,
            "STAGE NOT VERIFIED: "+marker
        )

    print("STAGE VERIFIED:",module)


def run_local_tracking(candidate,through):

    import numpy as np
    import yaml
    import rclpy

    from rclpy.signals import SignalHandlerOptions

    from action_msgs.msg import GoalStatus
    from control_msgs.action import FollowJointTrajectory
    from control_msgs.msg import JointTolerance

    from dynamic_task import peer_planner_core as core

    from dynamic_task.dynamic_grasp_v5_fast_test import (
        DynamicGrasp,
        check_start,
        wait
    )

    from dynamic_task.peer_transit_real import (
        acquire_target, ExecutionMonitor, wait_for_settled
    )

    from dynamic_task.peer_local_tracking import (
        PeerLocalTracker
    )

    from dynamic_task.peer_grasp_lift import (
        close_if_ready
    )

    profile = yaml.safe_load(
        (ROOT/"peer/config/motion_profile.yaml").read_text()
    )

    lock = open(
        ROOT/"peer/.auto_task.lock","a"
    )

    fcntl.flock(
        lock.fileno(),
        fcntl.LOCK_EX|fcntl.LOCK_NB
    )

    rclpy.init(
        args=REMAP,
        signal_handler_options=SignalHandlerOptions.NO
    )

    node = DynamicGrasp()

    tracker = PeerLocalTracker(
        node,
        profile,
        candidate["height_offset_mm"]
    )

    pending = None
    active = None
    result = None

    def stop_action():

        nonlocal active,result

        if active is None:
            return

        if not result.done():

            wait(
                node,
                active.cancel_goal_async(),
                1.
            )

        final = wait(node,result,3.)

        require(
            final.status in (
                GoalStatus.STATUS_CANCELED,
                GoalStatus.STATUS_SUCCEEDED
            ),
            "ARM STOP NOT VERIFIED"
        )

        active = None
        result = None

        require(wait_for_settled(node),"ARM STOP FEEDBACK NOT VERIFIED")
        print("ARM ACTION TERMINATED; JOINT FEEDBACK SETTLED")

    def settled():
        return wait_for_settled(node)

    def send_segment(segment):

        nonlocal pending,active,result

        goal = FollowJointTrajectory.Goal()

        goal.trajectory.joint_names = core.ARM

        goal.trajectory.points = (
            tracker.trajectory_points(segment)
        )

        for name in core.ARM:

            tolerance = JointTolerance()
            tolerance.name = name
            tolerance.position = .035

            goal.path_tolerance.append(
                tolerance
            )

            tolerance = JointTolerance()
            tolerance.name = name
            tolerance.position = .008

            goal.goal_tolerance.append(
                tolerance
            )

        goal.goal_time_tolerance.sec = 1

        require(
            node.fresh(),
            "TARGET STALE BEFORE COMMAND"
        )

        require(
            node.epoch==segment.epoch,
            "TARGET EPOCH CHANGED"
        )

        require(
            np.max(np.abs(
                node.q-segment.start_q
            ))<=.003,
            "LOCAL START POSITION CHANGED"
        )

        require(node.same_target(segment.geometry,node.geometry,limit=.004),
                "TARGET CHANGED BEFORE SEND")
        monitor.check()
        pending = (
            node.real_action.send_goal_async(goal)
        )

        handle = wait(node,pending,1.)
        pending = None
        require(handle.accepted,"LOCAL ACTION REJECTED")
        active = handle

        result = active.get_result_async()

        deadline = (
            time.monotonic()
            +segment.duration+2.
        )

        while not result.done():

            rclpy.spin_once(
                node,timeout_sec=.005
            )

            monitor.check()
            if (
                not node.fresh()
                or node.epoch!=segment.epoch
            ):

                stop_action()

                raise RuntimeError(
                    "TARGET OR FEEDBACK LOST"
                )

            if not node.same_target(
                segment.geometry,
                node.geometry,
                limit=.004
            ):

                print(
                    "LOCAL TARGET CHANGED: "
                    "CANCEL AND UPDATE"
                )

                stop_action()
                return False

            if time.monotonic()>deadline:

                stop_action()

                raise RuntimeError(
                    "LOCAL ACTION TIMEOUT"
                )

        final = result.result()

        active = None
        result = None

        require(
            final.status
            ==GoalStatus.STATUS_SUCCEEDED
            and final.result.error_code==0,
            "LOCAL ACTION FAILED"
        )

        require(settled(),"LOCAL ACTION END NOT SETTLED")
        monitor.check()
        require(np.max(np.abs(node.q-segment.end_q))<=.008,"LOCAL END ERROR")
        return True

    try:

        print("\n===== DYNAMIC LOCAL TRACKING =====")

        check_start(node)
        node.preflight()
        monitor=ExecutionMonitor(node,node.read(15,"Present Position"))
        node.execution_monitor=monitor
        monitor.ready()

        require(
            node.real_action.wait_for_server(
                timeout_sec=5.
            ),
            "ARM ACTION UNAVAILABLE"
        )

        g = acquire_target(node)

        require(
            node.same_target(
                candidate["geometry"],
                g,
                limit=.008
            ),
            "GLOBAL TARGET CHANGED"
        )

        require(
            np.max(np.abs(
                node.q
                -np.asarray(candidate["pregrasp_q"])
            ))<=.015,
            "NOT AT PLANNED PREGRASP"
        )

        require(
            settled(),
            "TRANSIT NOT SETTLED"
        )

        tracker.stage = "PREGRASP"
        epoch=node.epoch
        track_id=g["track_id"]
        started=time.monotonic()
        follow_commands=0
        next_report=0.

        node.ready_since = None
        node.history.clear()

        next_tick = time.monotonic()

        last_progress = time.monotonic()

        while rclpy.ok():

            rclpy.spin_once(
                node,timeout_sec=.005
            )

            require(
                time.monotonic()-last_progress<30.,
                "NO TRACKING PROGRESS"
            )

            require(node.epoch==epoch and not node.loss_pending and
                    node.target_id==track_id,"TARGET LOST OR ID CHANGED")
            monitor.check()
            if not node.fresh():
                node.ready_since = None
                continue
            if through=="follow" and time.monotonic()>=next_report:
                target=tracker.target_xyz(node.geometry,"PREGRASP")
                actual=tracker.ref.arm.fk(node.q)[:3,3]
                print("FOLLOW ERROR MM =",round(float(np.linalg.norm(target-actual))*1000,3),
                      "MOTION SEGMENTS =",follow_commands,flush=True)
                next_report=time.monotonic()+1.
            if through=="follow" and time.monotonic()-started>=15.:
                require(settled(),"FOLLOW END NOT SETTLED")
                print("PREGRASP FOLLOW WINDOW COMPLETE; MOTION SEGMENTS =",follow_commands)
                print("AUTO CLOSE = OFF; REVIEW TRACKING ERRORS")
                return True

            now = time.monotonic()

            if now<next_tick:
                continue

            next_tick = now+.1

            if tracker.aligned(tracker.stage):

                if tracker.stage=="PREGRASP":

                    require(
                        settled(),
                        "ARM NOT SETTLED"
                    )

                    if not tracker.aligned("PREGRASP"):
                        continue

                    if through=="follow":
                        continue
                    tracker.stage = "APPROACH"

                    node.ready_since = None

                    last_progress = time.monotonic()

                    print(
                        "STATE: PREGRASP -> APPROACH"
                    )

                    continue

                if tracker.stage=="APPROACH":

                    if through=="align":
                        require(settled(),"ALIGNMENT NOT SETTLED")
                        if tracker.aligned("APPROACH"):
                            print("LOCAL ALIGNMENT = PASS; AUTO CLOSE = OFF")
                            return True
                        continue

                    if node.ready_since is None:

                        node.ready_since = (
                            time.monotonic()
                        )

                    if not node.stable():
                        continue

                    require(
                        settled(),
                        "ARM NOT SETTLED FOR GRASP"
                    )

                    if close_if_ready(
                        node,tracker,arm_idle=True
                    ):

                        print("LOCAL TRACKING = PASS")
                        print("AUTO GRASP = PASS")

                        return True

                    continue

            node.ready_since = None

            segment = tracker.plan()

            if segment is None:

                if tracker.last_reason == (
                    "GLOBAL REPLAN REQUIRED"
                ):

                    raise RuntimeError(
                        "TARGET OUTSIDE LOCAL REGION: "
                        "GLOBAL REPLAN REQUIRED"
                    )

                continue

            if send_segment(segment):
                follow_commands+=1
                last_progress = time.monotonic()

        return False

    finally:

        try:

            if pending is not None:

                handle = wait(node,pending,2.)

                if handle.accepted:

                    active = handle
                    result = active.get_result_async()

            stop_action()

        except Exception as e:

            print("ARM STOP NOT VERIFIED:",e)
            print("USE PHYSICAL SAFETY STOP")

            raise

        finally:

            node.destroy_node()
            rclpy.try_shutdown()
            lock.close()


def run_real(through):

    require(
        ROOT.name==
        "openmanipulator-x-dynamic-grasp-v1",
        "WRONG PROJECT"
    )

    require(
        os.environ.get("ROS_DOMAIN_ID")=="201",
        "WRONG ROS DOMAIN"
    )

    require(
        os.environ.get(
            "PEER_FINAL_EXECUTE","0"
        )=="1",
        "REAL EXECUTION NOT AUTHORIZED"
    )

    require(
        not HANDOFF.exists(),
        "PREVIOUS CAPTURE RECORD EXISTS"
    )

    static_check()

    require(
        input(
            "Verify calibration, collision scene, "
            "clear workspace and emergency stop. "
            "Type START: "
        ).strip()=="START",
        "NOT AUTHORIZED"
    )

    os.environ["GRASP_EXECUTE"] = "0"
    os.environ["DYNAMIC_Z_MAX"] = "-0.050"
    os.environ["PEER_GRASP_EXECUTE"] = "1" if through in ("grasp","lift") else "0"
    print("TEST THROUGH =",through)

    old_mtime = (
        PLAN.stat().st_mtime_ns
        if PLAN.exists() else 0
    )

    print("\nSTATE: SEARCH -> PLAN")

    run_stage(
        "dynamic_task.peer_async_plan_export",
        [
            "ASYNC SNAPSHOT PLAN = PASS",
            "CANDIDATE PLAN SAVED ="
        ],
        args=REMAP
    )

    require(
        PLAN.is_file()
        and PLAN.stat().st_mtime_ns>old_mtime,
        "NO NEW CANDIDATE PLAN"
    )

    candidate = json.loads(
        PLAN.read_text()
    )

    require(
        candidate["dense_collision_check"]
        and candidate["execution_authorized"] is False,
        "INVALID CANDIDATE"
    )

    require(
        candidate["height_offset_mm"]==0,
        "UNSUPPORTED GRASP HEIGHT OFFSET"
    )

    if through=="plan":
        run_stage("dynamic_task.peer_transit_real",["REAL TRANSIT PREFLIGHT = PASS"],
                  env_extra={"PEER_TRANSIT_EXECUTE":"0"},args=REMAP)
        print("REAL PLAN AND TRANSIT PREFLIGHT = PASS; MOTION REQUESTS = 0")
        return
    print("\nSTATE: PLAN -> TRANSIT")

    run_stage(
        "dynamic_task.peer_transit_real",
        ["REAL TRANSIT = PASS"],
        env_extra={
            "PEER_TRANSIT_EXECUTE":"1"
        },
        args=REMAP
    )

    if through=="transit":
        print("TRANSIT TEST COMPLETE; AUTO CLOSE = OFF")
        return
    print("\nSTATE: TRANSIT -> TRACK")
    require(run_local_tracking(candidate,through),"LOCAL TASK NOT COMPLETED")
    if through in ("follow","align"):
        print("LOCAL TEST COMPLETE; AUTO CLOSE = OFF")
        return

    require(
        HANDOFF.is_file(),
        "CAPTURE HANDOFF MISSING"
    )

    if through=="grasp":
        print("GRASP TEST COMPLETE; LIFT = OFF")
        return
    print("\nSTATE: GRASP -> LIFT")

    run_stage(
        "dynamic_task.peer_grasp_lift",
        [
            "LIFT ONLY = PASS",
            "DYNAMIC PEER LIFT = PASS"
        ],
        env_extra={
            "PEER_LIFT_EXECUTE":"1"
        },
        args=["--lift"]
    )

    print("\n===== DYNAMIC PEER FINAL = PASS =====")
    print("PAYLOAD HELD")
    print("HOME RETURN = OFF")
    print("AUTOMATIC RETRY = OFF")


if __name__=="__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--real",
        action="store_true"
    )

    parser.add_argument("--through",choices=("plan","transit","follow","align","grasp","lift"),default="plan")
    args = parser.parse_args()

    try:

        if args.real:

            with open(
                ROOT/".dynamic_peer_final.lock","a"
            ) as lock:

                fcntl.flock(
                    lock.fileno(),
                    fcntl.LOCK_EX|fcntl.LOCK_NB
                )

                run_real(args.through)

        else:

            static_check()

    except (Exception,KeyboardInterrupt) as e:

        print(
            "DYNAMIC PEER STOPPED:",
            type(e).__name__,
            str(e)
        )

        print("NO AUTOMATIC RETRY")

        sys.exit(1)
