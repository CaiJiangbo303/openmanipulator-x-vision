import copy
import math
import time
import numpy as np
import rclpy

from dataclasses import dataclass

from moveit_msgs.srv import GetStateValidity
from trajectory_msgs.msg import JointTrajectoryPoint

from dynamic_task import peer_planner_core as core
from dynamic_task.peer_transit_real import wait


@dataclass
class LocalSegment:

    start_q: np.ndarray
    end_q: np.ndarray
    target_xyz: np.ndarray
    duration: float
    geometry: dict
    epoch: int
    stage: str


class PeerLocalTracker:

    def __init__(self,node,profile,height_offset_mm=0):

        self.node = node
        self.ref = node.reference

        self.vmax = float(profile["approach"])
        self.amax = float(profile["acceleration"])

        assert 0 < self.vmax <= .48
        assert 0 < self.amax <= .8

        self.height_offset = (
            float(height_offset_mm)/1000.
        )

        self.stage = "PREGRASP"

        self.last_reason = "INITIAL"
        self.last_print = 0.

    def status(self,reason):

        self.last_reason = reason

        now = time.monotonic()

        if now-self.last_print >= .8:

            print(
                "LOCAL TRACK:",
                reason,
                flush=True
            )

            self.last_print = now

    def target_xyz(self,g,stage):

        key = (
            "pregrasp_xyz_m"
            if stage=="PREGRASP"
            else "grasp_xyz_m"
        )

        p = np.asarray(
            g[key],dtype=float
        ).copy()

        p[2] += self.height_offset

        return p

    def joint_limits(self,q):

        return bool(
            np.all(np.isfinite(q))
            and np.all(q>core.LIMITS[:,0])
            and np.all(q<core.LIMITS[:,1])
        )

    def solve(self,xyz,q0):

        pitch = float(np.sum(q0[1:]))

        candidates = []

        seeds = list(
            self.ref.seeds(xyz,pitch)
        )

        seeds.extend(
            core.ik_seeds(xyz)
        )

        for q in seeds:

            q = np.asarray(q,dtype=float)

            if not self.joint_limits(q):
                continue

            error = np.linalg.norm(
                self.ref.arm.fk(q)[:3,3]-xyz
            )

            if error>.002:
                continue

            delta = q-q0

            # Reject discontinuous local IK branches.
            # Larger moves belong to global planning.
            if np.max(np.abs(delta))>.4:
                continue

            pitch_change = abs(
                np.sum(q[1:])-pitch
            )

            cost = (
                np.linalg.norm(delta)
                +.25*pitch_change
            )

            candidates.append((cost,q))

        if not candidates:
            return None

        return min(
            candidates,key=lambda x:x[0]
        )[1]

    def make_segment(self,g,stage):

        if not self.node.fresh():

            self.status("STALE DATA")
            return None

        q0 = self.node.q.copy()

        xyz = self.target_xyz(g,stage)

        tcp = self.ref.arm.fk(q0)[:3,3]

        error = float(
            np.linalg.norm(xyz-tcp)
        )

        if error>.035:

            self.status("GLOBAL REPLAN REQUIRED")
            return None

        if error<=.003:

            self.status(
                stage+" ALIGNED"
            )

            return None

        # Solve an intermediate Cartesian waypoint, not the entire approach.
        # The archived approach changes joint3 by 0.411 rad; keep the
        # 0.4 rad branch guard and 0.1 rad command guard on local moves.
        desired = None
        for step in (.004,.002,.001):
            waypoint = tcp + (xyz-tcp)*min(1.,step/error)
            desired = self.solve(waypoint,q0)
            if desired is not None:
                break
        if desired is None:
            self.status("NO CONTINUOUS LOCAL IK")
            return None

        delta = desired-q0

        distance = float(
            np.max(np.abs(delta))
        )

        if distance<1e-6:
            return None

        # Preserve the original maximum joint step.
        q1 = q0+delta*min(
            1.,.1/distance
        )

        distance = float(
            np.max(np.abs(q1-q0))
        )

        predicted=self.ref.arm.fk(q1)[:3,3]
        if np.linalg.norm(xyz-predicted)>=error-1e-5:
            self.status("NO CARTESIAN PROGRESS")
            return None

        # Cubic interpolation with zero endpoint
        # velocities. Respect Peer speed/acceleration.
        duration = max(
            .14,
            1.5*distance/self.vmax,
            math.sqrt(
                6.*distance/self.amax
            )
        )*1.03

        return LocalSegment(
            start_q=q0,
            end_q=q1,
            target_xyz=xyz,
            duration=duration,
            geometry=copy.deepcopy(g),
            epoch=self.node.epoch,
            stage=stage
        )

    def validate_samples(self,segment):
        msg=self.node.joint_msg
        if msg is None:
            return False
        joints=dict(zip(msg.name,msg.position))
        if not all(n in joints for n in core.ARM):
            return False
        delta=segment.end_q-segment.start_q
        count=max(5,int(np.ceil(np.max(np.abs(delta))/.003))+1)
        futures=[]
        deadline=time.monotonic()+.20
        try:
            for u in np.linspace(0.,1.,count):
                q=segment.start_q+u*delta
                if not self.joint_limits(q):
                    return False
                values=dict(joints)
                values.update(zip(core.ARM,q.tolist()))
                req=GetStateValidity.Request()
                req.group_name=""
                req.robot_state.is_diff=True
                req.robot_state.joint_state.name=list(values)
                req.robot_state.joint_state.position=list(values.values())
                futures.append(self.node.validity.call_async(req))
            while not all(f.done() for f in futures):
                if time.monotonic()>=deadline:
                    self.status("COLLISION SERVICE TIMEOUT")
                    return False
                rclpy.spin_once(self.node,timeout_sec=.002)
                if not self.node.fresh() or self.node.epoch!=segment.epoch:
                    return False
            for f in futures:
                res=f.result()
                if res is None or not res.valid:
                    if res is not None:
                        for c in res.contacts:
                            print("LOCAL COLLISION:",c.contact_body_1,c.contact_body_2,
                                  "DEPTH MM =",c.depth*1000)
                    return False
            return True
        finally:
            for f in futures:
                if not f.done():
                    f.cancel()


    def validate(self,segment):

        if not self.node.fresh():
            return False

        if self.node.epoch!=segment.epoch:
            return False

        if not self.node.update_scene(
            segment.geometry
        ):
            return False

        if not self.validate_samples(segment):
            self.status("LOCAL PATH INVALID OR CHECK TIMEOUT")
            return False

        if not self.node.fresh():
            return False

        if self.node.epoch!=segment.epoch:
            return False

        latest = self.node.geometry

        if not self.node.same_target(
            segment.geometry,
            latest,
            limit=.004
        ):

            self.status(
                "TARGET UPDATED: REPLAN"
            )

            return False

        if np.max(np.abs(
            self.node.q-segment.start_q
        ))>.003:

            self.status(
                "START STATE UPDATED"
            )

            return False

        return True

    def trajectory_points(self,segment):

        # Both endpoints have zero velocity.
        # The cubic curve remains on the checked
        # joint-space segment.

        points = []

        for stamp,q in (
            (.05,segment.start_q),
            (
                .05+segment.duration,
                segment.end_q
            )
        ):

            p = JointTrajectoryPoint()

            p.positions = q.tolist()
            p.velocities = [0.]*4

            ns = round(stamp*1e9)

            p.time_from_start.sec = (
                ns//1000000000
            )

            p.time_from_start.nanosec = (
                ns%1000000000
            )

            points.append(p)

        return points

    def plan(self,stage=None):

        if stage is None:
            stage = self.stage

        assert stage in (
            "PREGRASP","APPROACH"
        )

        if not self.node.fresh():
            return None

        g = copy.deepcopy(
            self.node.geometry
        )

        segment = self.make_segment(
            g,stage
        )

        if segment is None:
            return None

        if not self.validate(segment):
            return None

        self.status(
            "LOCAL TRAJECTORY READY"
        )

        return segment

    def aligned(self,stage):

        if not self.node.fresh():
            return False

        xyz = self.target_xyz(
            self.node.geometry,stage
        )

        tcp = self.ref.arm.fk(
            self.node.q
        )[:3,3]

        return bool(
            np.linalg.norm(tcp-xyz)<=.003
        )
